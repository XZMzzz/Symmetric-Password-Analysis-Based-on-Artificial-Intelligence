import csv
import numpy as np
from scipy.stats import entropy, chisquare
from scipy.fft import fft
from scipy.signal import correlate
import warnings
import re
from collections import Counter

warnings.filterwarnings("ignore")


def bytes_to_bitstream(byte_data: bytes) -> list:
    """
    将字节数据转换为二进制比特流
    """
    bits = []
    for b in byte_data:
        for i in range(7, -1, -1):
            bits.append((b >> i) & 1)
    return bits


def calculate_frequency_test(bits: list) -> float:
    """
    1. 频数检验（Frequency Test）
    检验序列中0和1的比例是否接近相等，评估整体随机性。
    """
    n = len(bits)
    if n < 1:
        return 0.0

    s = sum(2 * bit - 1 for bit in bits)
    abs_s = abs(s)

    try:
        from scipy.stats import norm
        p_value = norm.sf(abs_s / np.sqrt(n)) * 2
    except (OverflowError, ZeroDivisionError):
        p_value = 0.0

    return max(p_value, 1e-10)


def calculate_runs_test(bits: list) -> float:
    """
    2. 游程检验（Runs Test）
    检测序列中连续相同位的最大长度分布是否符合随机预期。
    """
    n = len(bits)
    if n <= 1:
        return 0.0

    pi = sum(bits) / n
    tau = 2.0 / np.sqrt(n)

    if abs(pi - 0.5) >= tau:
        return 0.0

    v_n_obs = 1
    for i in range(1, n):
        if bits[i] != bits[i - 1]:
            v_n_obs += 1

    try:
        from scipy.stats import norm
        denominator = 2 * n * pi * (1 - pi)
        if denominator == 0:
            return 0.0
        numerator = abs(v_n_obs - 2 * n * pi * (1 - pi))
        p_value = norm.sf(numerator / np.sqrt(denominator)) * 2
    except (OverflowError, ZeroDivisionError):
        p_value = 0.0

    return max(p_value, 1e-10)


def calculate_runs_distribution(hex_string: str) -> list:
    """
    计算十六进制字符串的游程分布特征。
    """
    try:
        byte_data = bytes.fromhex(hex_string)
        binary_str = ''.join(format(b, '08b') for b in byte_data)
    except ValueError:
        print(f"Invalid hex string: {hex_string}")
        return []

    if not binary_str:
        return []

    runs = re.findall(r'(.)\1*', binary_str)
    run_lengths = [len(match.group(0)) for match in re.finditer(r'(.)\1*', binary_str)]
    run_counts = Counter(run_lengths)

    if not run_counts:
        return []

    max_length = max(run_counts.keys())
    run_dist = [run_counts.get(length, 0) for length in range(1, max_length + 1)]

    # 限制最大长度，避免向量过大
    max_run_length = 20
    if len(run_dist) > max_run_length:
        run_dist = run_dist[:max_run_length]
    else:
        run_dist.extend([0] * (max_run_length - len(run_dist)))

    return run_dist


def calculate_fft_features(bits: list, top_k=5) -> list:
    """
    计算二进制流的 FFT 相关特征。
    """
    if len(bits) < 2:
        return [0.0] * (4 + 2 * top_k)

    # 将比特流转换为信号 (-1, 1)
    signal = np.array([(2 * bit) - 1 for bit in bits], dtype=np.float64)

    # 执行 FFT
    fft_vals = fft(signal)
    # 幅值和相位
    magnitudes = np.abs(fft_vals)
    phases = np.angle(fft_vals)

    # --- 幅值统计 ---
    mag_mean = np.mean(magnitudes)
    mag_std = np.std(magnitudes)
    from scipy.stats import skew, kurtosis
    mag_skew = skew(magnitudes) if len(magnitudes) > 2 else 0.0
    mag_kurt = kurtosis(magnitudes) if len(magnitudes) > 3 else 0.0

    # --- 相位统计 ---
    phase_mean = np.mean(phases)
    phase_std = np.std(phases)
    phase_skew = skew(phases) if len(phases) > 2 else 0.0
    phase_kurt = kurtosis(phases) if len(phases) > 3 else 0.0

    # --- 提取 top_k 个能量最高的频率分量 ---
    # 找到幅值最大的 top_k 个索引（忽略直流分量 DC）
    sorted_indices = np.argsort(magnitudes)[::-1][1:top_k + 1]  # 排序并去掉 DC (index 0)
    top_freq_mags = magnitudes[sorted_indices]
    top_freq_phases = phases[sorted_indices]

    # 确保总是返回 top_k 个值，不足则补0
    top_freq_mags_padded = np.pad(top_freq_mags, (0, max(0, top_k - len(top_freq_mags))), mode='constant')
    top_freq_phases_padded = np.pad(top_freq_phases, (0, max(0, top_k - len(top_freq_phases))), mode='constant')

    return [
        mag_mean, mag_std, mag_skew, mag_kurt,
        phase_mean, phase_std, phase_skew, phase_kurt
    ] + top_freq_mags_padded.tolist() + top_freq_phases_padded.tolist()


def calculate_advanced_stats(hex_string: str) -> list:
    """
    计算增强的统计特征
    """
    try:
        byte_data = bytes.fromhex(hex_string)
    except ValueError:
        print(f"Invalid hex string: {hex_string}")
        return [0.0] * 20  # 返回固定长度的零向量

    # 1. 字节熵
    byte_counts = Counter(byte_data)
    byte_probs = [count / len(byte_data) for count in byte_counts.values()]
    shannon_entropy_bytes = entropy(byte_probs, base=2)

    # 2. 汉明权重（1的个数占总位数的比例）
    total_bits = len(byte_data) * 8
    ones_count = sum(bin(b).count('1') for b in byte_data)
    hamming_weight = ones_count / total_bits if total_bits > 0 else 0.0

    # 3. 卡方检验 (字节分布均匀性)
    byte_counts_arr = [byte_counts.get(i, 0) for i in range(256)]
    expected = len(byte_data) / 256
    if expected > 0:
        chi2_val, _ = chisquare(byte_counts_arr, f_exp=[expected] * 256)
    else:
        chi2_val = 0.0

    # 4. 互信息（相邻字节）
    if len(byte_data) > 1:
        joint_counts = Counter(zip(byte_data[:-1], byte_data[1:]))
        px = Counter(byte_data[:-1])
        py = Counter(byte_data[1:])
        total_pairs = len(byte_data) - 1

        mutual_info = 0.0
        for (x, y), count in joint_counts.items():
            p_xy = count / total_pairs
            p_x = px[x] / (len(byte_data) - 1)
            p_y = py[y] / (len(byte_data) - 1)
            if p_x > 0 and p_y > 0 and p_xy > 0:
                mutual_info += p_xy * np.log2(p_xy / (p_x * p_y))
    else:
        mutual_info = 0.0

    # 5. 自相关（滞后1）
    if len(byte_data) > 1:
        correlation = correlate(np.array(byte_data), np.array(byte_data), mode='full')
        mid_point = len(correlation) // 2
        lag_1_corr = correlation[mid_point + 1] / correlation[mid_point]
    else:
        lag_1_corr = 0.0

    # 6. 字节方差
    byte_variance = np.var(list(byte_data))

    # 7. 字节偏度和峰度
    from scipy.stats import skew, kurtosis
    byte_skewness = skew(list(byte_data))
    byte_kurtosis = kurtosis(list(byte_data))

    # 8. 最长重复子串长度（一种复杂度指标）
    s = hex_string.lower()
    n = len(s)
    max_rep_len = 0
    for i in range(n):
        for j in range(i + 2, n):  # 至少2个字符才考虑重复
            substr = s[i:j]
            if s.count(substr) >= 2:
                max_rep_len = max(max_rep_len, len(substr))

    # 归一化
    normalized_max_rep_len = max_rep_len / n if n > 0 else 0.0

    return [
        shannon_entropy_bytes, hamming_weight, chi2_val, mutual_info,
        lag_1_corr, byte_variance, byte_skewness, byte_kurtosis, normalized_max_rep_len
    ]


def calculate_block_and_chi_features(hex_string: str) -> list:
    """
    计算基于分组大小和卡方的核心区分特征
    """
    try:
        byte_data = bytes.fromhex(hex_string)
        length = len(byte_data)
        if length < 16:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        # 1. 8字节块重复率 (DES 嫌疑)
        blocks_8 = [byte_data[i:i + 8] for i in range(0, (length // 8) * 8, 8)]
        if blocks_8:
            rep_8 = 1.0 - (len(set(blocks_8)) / len(blocks_8))
        else:
            rep_8 = 0.0

        # 2. 16字节块重复率 (AES 嫌疑)
        blocks_16 = [byte_data[i:i + 16] for i in range(0, (length // 16) * 16, 16)]
        if blocks_16:
            rep_16 = 1.0 - (len(set(blocks_16)) / len(blocks_16))
        else:
            rep_16 = 0.0

        # 3. 字节分布卡方值
        byte_counts = [0] * 256
        for b in byte_data:
            byte_counts[b] += 1
        expected = length / 256
        if expected > 0:
            chi2_bytes, _ = chisquare(byte_counts, f_exp=[expected] * 256)
        else:
            chi2_bytes = 0.0

        # 4. Nibble 分布卡方值 (针对 DES S-box)
        nibble_counts = [0] * 16
        for b in byte_data:
            nibble_counts[b >> 4] += 1  # 高4位
            nibble_counts[b & 0x0F] += 1  # 低4位
        expected_nibble = (length * 2) / 16
        if expected_nibble > 0:
            chi2_nibbles, _ = chisquare(nibble_counts, f_exp=[expected_nibble] * 16)
        else:
            chi2_nibbles = 0.0

        # 5. 基于汉明距离的块内扩散特征 (计算相邻块间汉明距离)
        if len(blocks_16) > 1:
            hamming_dists = []
            for i in range(len(blocks_16) - 1):
                xor_result = bytes(a ^ b for a, b in zip(blocks_16[i], blocks_16[i + 1]))
                dist = sum(bin(b).count('1') for b in xor_result)
                hamming_dists.append(dist)

            if hamming_dists:
                avg_hamming_dist = np.mean(hamming_dists)
                std_hamming_dist = np.std(hamming_dists)
            else:
                avg_hamming_dist = std_hamming_dist = 0.0
        else:
            avg_hamming_dist = std_hamming_dist = 0.0

        # 6. 8字节块的汉明距离特征
        if len(blocks_8) > 1:
            hamming_dists_8 = []
            for i in range(len(blocks_8) - 1):
                xor_result = bytes(a ^ b for a, b in zip(blocks_8[i], blocks_8[i + 1]))
                dist = sum(bin(b).count('1') for b in xor_result)
                hamming_dists_8.append(dist)

            if hamming_dists_8:
                avg_hamming_dist_8 = np.mean(hamming_dists_8)
            else:
                avg_hamming_dist_8 = 0.0
        else:
            avg_hamming_dist_8 = 0.0

        # 7. 滑动窗口熵 (局部熵)
        window_size = 16
        entropies = []
        for i in range(0, length - window_size + 1, window_size):
            window = byte_data[i:i + window_size]
            if window:
                win_counts = Counter(window)
                win_probs = [count / len(window) for count in win_counts.values()]
                win_entropy = entropy(win_probs, base=2)
                entropies.append(win_entropy)

        if entropies:
            local_entropy_mean = np.mean(entropies)
            local_entropy_std = np.std(entropies)
        else:
            local_entropy_mean = local_entropy_std = 0.0

        return [
            rep_8, rep_16, chi2_bytes, chi2_nibbles,
            avg_hamming_dist, std_hamming_dist, avg_hamming_dist_8,
            local_entropy_mean, local_entropy_std
        ]
    except:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def extract_features(hex_string: str) -> list:
    """
    提取所有特征
    """
    byte_data = bytes.fromhex(hex_string)
    bits = bytes_to_bitstream(byte_data)

    freq_test = calculate_frequency_test(bits)
    runs_test = calculate_runs_test(bits)
    runs_dist = calculate_runs_distribution(hex_string)
    fft_features = calculate_fft_features(bits)
    advanced_stats = calculate_advanced_stats(hex_string)
    block_chi_features = calculate_block_and_chi_features(hex_string)

    # 组合所有特征
    all_features = [
                       freq_test, runs_test
                   ] + runs_dist + fft_features + advanced_stats + block_chi_features

    return all_features


def main():
    input_file = 'encrypted_data_uniform_len.csv'  # 输入文件名
    output_file = 'combined_nist_structural_runs_features_with_labels.csv'  # 输出文件名

    features_list = []
    labels_list = []

    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)  # 跳过表头
        for row in reader:
            hex_string = row[0]  # 第一列为十六进制密文
            label = row[1]  # 第二列为标签
            try:
                features = extract_features(hex_string)
                features_list.append(features)
                labels_list.append(label)
            except Exception as e:
                print(f"Error processing row: {row}, Error: {e}")

    # 写入CSV
    if features_list:
        num_features = len(features_list[0])
        header = ['feature_' + str(i) for i in range(num_features)] + ['label']
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for feats, label in zip(features_list, labels_list):
                writer.writerow(feats + [label])

    print(f"特征提取完成，共处理 {len(features_list)} 条数据，特征维度为 {num_features}，结果保存至 {output_file}")


if __name__ == "__main__":
    main()