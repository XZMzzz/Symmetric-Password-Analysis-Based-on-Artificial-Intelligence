import csv
import numpy as np
from scipy.stats import norm, chi2
import warnings

warnings.filterwarnings("ignore")  # 忽略计算中可能出现的警告


def bytes_to_bitstream(byte_data: bytes) -> list:
    """将字节数据转换为二进制比特流"""
    bits = []
    for b in byte_data:
        for i in range(7, -1, -1):
            bits.append((b >> i) & 1)
    return bits


def approximate_entropy_test_statistic(bits: list, m: int = 2) -> float:
    """
    1. 近似熵检验统计量 (ApEn)
    衡量序列的复杂度。m是嵌入维数。
    返回 ApEn 统计量本身。
    """
    n = len(bits)
    if n < m + 1:
        return 0.0

    def phi(m_val: int) -> float:
        temp_list = [tuple(bits[i:i + m_val]) for i in range(n - m_val + 1)]
        unique_patterns = {}
        for pattern in temp_list:
            unique_patterns[pattern] = unique_patterns.get(pattern, 0) + 1
        probs = [count / len(temp_list) for count in unique_patterns.values()]
        # Ensure no zero probabilities for log calculation
        entropy = -sum(p * np.log2(p) for p in probs if p > 0)
        return entropy

    try:
        apen = phi(m) - phi(m + 1)
        # Return the ApEn statistic directly
        return apen
    except (OverflowError, ValueError, ZeroDivisionError):
        return 0.0


def cumulative_sums_forward_statistic(bits: list) -> float:
    """
    2. 累积和检测统计量 (Forward Max)
    检测序列中累积偏移是否过大。
    返回正向累积和的最大绝对值。
    """
    n = len(bits)
    if n < 1:
        return 0.0

    x = [(bit * 2) - 1 for bit in bits]  # Convert 0,1 to -1,1
    cumsums = np.cumsum(x)
    # Return the maximum absolute value of the cumulative sum
    return float(np.max(np.abs(cumsums)))


def frequency_within_block_test_statistic(bits: list, block_size: int = 128) -> float:
    """
    3. 块内频数检验统计量 (Chi-square)
    检验序列被分成固定大小的块后，每一块内 0 和 1 的比例。
    返回卡方统计量。
    """
    n = len(bits)
    if n < block_size:
        return 0.0

    num_blocks = n // block_size
    chi_sq_sum = 0.0

    for i in range(num_blocks):
        block = bits[i * block_size: (i + 1) * block_size]
        ones_count = sum(block)
        zeros_count = block_size - ones_count
        expected = block_size / 2.0
        chi_sq_sum += (ones_count - expected) ** 2 / expected
        chi_sq_sum += (zeros_count - expected) ** 2 / expected

    return chi_sq_sum


def discrete_fourier_transform_test_statistic(bits: list) -> float:
    """
    4. 离散傅里叶变换测试统计量 (Peak Height)
    寻找频域中的峰值，检测周期性偏差。
    返回高频部分超过阈值的点数（一种衡量周期性的指标）。
    """
    n = len(bits)
    if n < 1:
        return 0.0

    x = np.array([(2 * bit) - 1 for bit in bits])
    fft_x = np.fft.fft(x)
    mod = np.abs(fft_x[:n // 2])
    threshold = np.sqrt(3 * n)
    N_1 = sum(1 for mag in mod if mag < threshold)
    # Alternative: Return the number of peaks below threshold (or max magnitude itself)
    # Here we return the max magnitude directly
    return float(np.max(mod))


def longest_run_of_ones_in_block_statistic(bits: list) -> float:
    """
    5. 最长1游程测试统计量 (Max Run Length)
    直接返回序列中最长连续1的长度。
    """
    n = len(bits)
    if n < 128:  # Minimum recommended size for this test
        return 0.0

    # Use a standard block size, e.g., 128
    block_size = 128
    num_blocks = n // block_size
    max_run_across_blocks = 0

    for i in range(num_blocks):
        block = bits[i * block_size: (i + 1) * block_size]
        run_len = 0
        max_run_in_block = 0
        for bit in block:
            if bit == 1:
                run_len += 1
                max_run_in_block = max(max_run_in_block, run_len)
            else:
                run_len = 0
        max_run_across_blocks = max(max_run_across_blocks, max_run_in_block)

    return float(max_run_across_blocks)


def maurers_universal_statistic(bits: list, L: int = 8, Q: int = 10) -> float:
    """
    6. 全局通用测试统计量 (Fn)
    评估序列的压缩性，与熵有关。
    返回 Fn 统计量本身。
    """
    n = len(bits)
    if n < Q * (2 ** L) + L:
        return 0.0

    K = (n - L * Q) // L
    if K < 387840:
        return 0.0

    T = {}
    for i in range(Q):
        block_str = ''.join(map(str, bits[i * L:(i + 1) * L]))
        T[block_str] = i + 1

    sum_log_dist = 0.0
    for i in range(Q, Q + K):
        block_str = ''.join(map(str, bits[i * L:(i + 1) * L]))
        if block_str in T:
            distance = i + 1 - T[block_str]
            sum_log_dist += np.log2(distance)
            T[block_str] = i + 1
        else:
            T[block_str] = i + 1

    fn = sum_log_dist / K
    # Return the Fn statistic directly
    return fn


def random_excursions_test_statistic(bits: list) -> float:
    """
    7. 随机游走测试统计量 (Combined State Mean)
    返回游走过程中所有状态（-7 to -1, 1 to 7）平均访问次数的某种综合指标（如均值）。
    为了返回单个值，这里返回所有状态平均访问次数的均值。
    """
    n = len(bits)
    x = [(bit * 2) - 1 for bit in bits]
    state_counts = {s: [] for s in [-7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7]}
    state = 0
    cycle_start = 0
    cycles = 0

    for i, e in enumerate(x):
        state += e
        if state == 0:
            cycles += 1
            for s in state_counts:
                state_counts[s].append(0)
            cycle_start = i + 1
        elif state in state_counts:
            if len(state_counts[state]) > 0:
                state_counts[state][-1] += 1

    # Truncate lists to actual number of cycles
    for s in state_counts:
        state_counts[s] = state_counts[s][:cycles]

    all_means = []
    for s in sorted(state_counts.keys()):
        if len(state_counts[s]) > 0:
            mean_obs = np.mean(state_counts[s]) if state_counts[s] else 0.0
            all_means.append(mean_obs)
        else:
            all_means.append(0.0)
    # Return the average of all state means
    return np.mean(all_means) if all_means else 0.0


def random_excursions_variant_test_statistic(bits: list) -> float:
    """
    8. 随机游走频率测试统计量 (Total State Count)
    返回游走过程中所有状态（-9 to 9, excluding 0）的总访问次数。
    为了返回单个值，这里返回总访问次数。
    """
    n = len(bits)
    x = [(bit * 2) - 1 for bit in bits]
    state_counts = {s: 0 for s in range(-9, 10) if s != 0}

    state = 0
    for e in x:
        state += e
        if state in state_counts:
            state_counts[state] += 1

    # Return the total count across all states
    return sum(state_counts.values())


def runs_test_statistic(bits: list) -> float:
    """
    9. 游程检验统计量 (V_n(obs))
    检测序列中连续相同位的最大长度分布是否符合随机预期。
    返回观察到的游程数 V_n(obs)。
    """
    n = len(bits)
    if n <= 1:
        return 0.0

    v_n_obs = 1
    for i in range(1, n):
        if bits[i] != bits[i - 1]:
            v_n_obs += 1

    return v_n_obs


def serial_test_statistic(bits: list, m: int = 2) -> float:
    """
    10. 重叠模块匹配检验统计量 (Combined Chi-square)
    检查序列中重叠的 m-bit 模块的频率。
    为了返回单个值，这里返回 m 长度模式的卡方统计量。
    """
    n = len(bits)
    if n < m:
        return 0.0

    def count_patterns(pattern_len):
        counts = {}
        if n < pattern_len: return counts
        for i in range(n - pattern_len + 1): # Overlapping
            pattern = tuple(bits[i:i + pattern_len])
            counts[pattern] = counts.get(pattern, 0) + 1
        return counts

    counts_m = count_patterns(m)

    exp_m = (n - m + 1) / (2 ** m) if m > 0 else 1

    chi_sq_m = sum((obs - exp_m) ** 2 / exp_m for obs in counts_m.values()) if exp_m > 0 else 0

    return chi_sq_m


def calculate_structural_run_features(bits: list) -> list:
    """
    11. 结构统计：游程长度分布特征
    计算不同长度游程（连续0或1）的分布。这里是10个特征。
    返回0-run和1-run的某些统计量（如均值、标准差、最大值等），总共10个。
    """
    n = len(bits)
    if n == 0:
        return [0.0] * 10

    runs_0 = []
    runs_1 = []
    current_run_length = 1
    current_bit = bits[0]

    for bit in bits[1:]:
        if bit == current_bit:
            current_run_length += 1
        else:
            if current_bit == 0:
                runs_0.append(current_run_length)
            else:
                runs_1.append(current_run_length)
            current_bit = bit
            current_run_length = 1

    # Handle the last run
    if current_bit == 0:
        runs_0.append(current_run_length)
    else:
        runs_1.append(current_run_length)

    features = []
    # For each type of run (0s and 1s), calculate 5 statistics
    for run_list in [runs_0, runs_1]:
        if run_list:
            features.append(np.max(run_list))       # Max length
            features.append(np.mean(run_list))      # Mean length
            features.append(np.std(run_list))       # Std dev of length
            features.append(len(run_list))          # Total number of runs
            features.append(np.median(run_list))    # Median length
        else:
            features.extend([0.0, 0.0, 0.0, 0.0, 0.0]) # If no runs of this type

    # Total features now: 5 (for 0-runs) + 5 (for 1-runs) = 10
    return features


def extract_combined_features_from_hex(hex_string: str) -> list:
    """
    从十六进制密文字符串中提取10个NIST核心测试统计量和10个结构统计特征
    总共20个特征。
    """
    try:
        ciphertext_bytes = bytes.fromhex(hex_string)
        bitstream = bytes_to_bitstream(ciphertext_bytes)

        features = []

        # 10 NIST Core Statistical Tests (1 value each)
        features.append(approximate_entropy_test_statistic(bitstream))
        features.append(cumulative_sums_forward_statistic(bitstream))
        features.append(frequency_within_block_test_statistic(bitstream))
        features.append(discrete_fourier_transform_test_statistic(bitstream))
        features.append(longest_run_of_ones_in_block_statistic(bitstream))
        features.append(maurers_universal_statistic(bitstream))
        features.append(random_excursions_test_statistic(bitstream))
        features.append(random_excursions_variant_test_statistic(bitstream))
        features.append(runs_test_statistic(bitstream))
        features.append(serial_test_statistic(bitstream))

        # 10 Structural Run Statistics Features
        features.extend(calculate_structural_run_features(bitstream))

        # Total Features: 10 (NIST) + 10 (Structural) = 20 features
        return features
    except Exception as e:
        print(f"处理密文 '{hex_string}' 时出错: {e}")
        return [0.0] * 20 # Return default values for 20 features


def main():
    input_file = "encrypted_data_uniform_len.csv"
    output_file = "combined_nist_structural_features_20d_with_labels.csv"

    print(f"正在从 {input_file} 读取数据并提取融合的 20 维特征...")

    features_and_labels = []

    with open(input_file, mode='r', encoding='utf-8') as infile:
        reader = csv.DictReader(infile)

        for row_num, row in enumerate(reader, start=1):
            hex_ciphertext = row['ciphertext']
            label = int(row['label'])

            features = extract_combined_features_from_hex(hex_ciphertext)

            record_dict = {f'feature_{i}': feat for i, feat in enumerate(features)}
            record_dict['label'] = label
            features_and_labels.append(record_dict)

            if row_num % 500 == 0:
                print(f"已处理 {row_num} 条记录...")

    print(f"特征提取完成，共 {len(features_and_labels)} 条记录。")
    print(f"每条记录包含 {len(features)} 个融合特征。")
    print("正在将特征和标签写入 CSV 文件...")

    num_features = len(features_and_labels[0]) - 1
    fieldnames = [f'feature_{i}' for i in range(num_features)] + ['label']

    with open(output_file, mode='w', newline='', encoding='utf-8') as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(features_and_labels)

    print(f"特征提取完成！结果已保存至 {output_file}")
    print(f"特征文件维度: {len(features_and_labels)} x {num_features + 1} (包含标签列)")


if __name__ == "__main__":
    main()