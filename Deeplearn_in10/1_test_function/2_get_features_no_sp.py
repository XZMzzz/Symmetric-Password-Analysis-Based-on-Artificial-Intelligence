import pandas as pd
import numpy as np
import re
from collections import Counter
from scipy.fft import fft
from scipy.stats import norm, entropy as shannon_entropy
import math
import warnings

warnings.filterwarnings('ignore')


class CryptoFeatureExtractor:
    """
    增强版密文特征提取器：融合 NIST 统计量、游程、FFT 和文本特征。
    """

    def __init__(self):
        self.feature_names = self._generate_feature_names()

    def _generate_feature_names(self):
        features = []

        # 1. 核心 NIST 统计量特征 (10个核心测试)
        nist_features = [
            'nist_block_freq_stat',  # The Frequency Test within a Block
            'nist_long_run_stat',  # The Longest Run of Ones in a Block
            'nist_fft_peak',  # The Discrete Fourier Transform Test (Peak magnitude)
            'nist_app_entropy',  # Approximate Entropy Test (Entropy value)
            'nist_maurer_stat',  # Maurer's Universal Test (Computed statistic)
            'nist_serial_delta',  # Serial Test (Delta statistic)
            'nist_cumsum_max',  # Cumulative Sums Test (Forward Max)
            'nist_cumsum_min',  # Cumulative Sums Test (Forward Min)
            'nist_runs_stat',  # The Runs Test (Vn formula)
            'nist_rank_stat',  # Binary Matrix Rank Test (Approximated)
            'nist_dft_stat',  # Additional DFT variance
            'nist_complexity_stat'  # Linear Complexity Test
        ]
        features.extend(nist_features)

        # 2. 游程分布特征 (增强版)
        for i in range(1, 11):
            features.append(f'run_len_{i}')
        features.extend(['run_ratio', 'long_run_tendency'])

        # 3. FFT 特征
        features.extend(['fft_power_total', 'fft_power_low', 'fft_power_mid', 'fft_power_high'])
        features.extend(['fft_std', 'fft_skew', 'fft_kurtosis', 'fft_dominant_freq'])

        # 4. 基础文本与统计特征
        features.extend(['byte_entropy', 'bit_density', 'byte_mean', 'byte_std'])
        features.extend(['chi_square', 'monte_carlo_pi', 'serial_correlation'])

        return features

    def _bits_from_hex(self, hex_str):
        """Hex字符串转比特流"""
        try:
            # 移除填充字符并转换
            clean_hex = hex_str.strip().lower().replace(' ', '')
            # 去除常见的填充后缀（可选，视数据而定）
            clean_hex = re.sub(r'0{4,}$', '', clean_hex)
            byte_data = bytes.fromhex(clean_hex)
            bits = []
            for byte in byte_data:
                bits.extend([int(b) for b in f"{byte:08b}"])
            return np.array(bits, dtype=int), byte_data
        except:
            return np.array([], dtype=int), b''

    # --- NIST 特征提取模块 (核心部分) ---

    def _feature_nist_block_frequency(self, bits, num_blocks=10):
        """The Frequency Test within a Block"""
        if len(bits) == 0: return 0.0
        n = len(bits)
        block_size = n // num_blocks
        if block_size == 0: return 0.0

        proportions = []
        for i in range(num_blocks):
            block = bits[i * block_size: (i + 1) * block_size]
            pi = np.sum(block) / block_size
            proportions.append(pi)

        # NIST 统计量公式
        chi2 = 4 * block_size * sum((p - 0.5) ** 2 for p in proportions)
        return float(chi2)

    def _feature_nist_longest_run(self, bits):
        """The Longest Run of Ones in a Block"""
        if len(bits) < 128: return 0.0  # NIST 要求最小长度
        if len(bits) >= 750000:
            block_size = 10000
        elif len(bits) >= 6272:
            block_size = 128
        else:
            block_size = 8

        num_blocks = len(bits) // block_size
        if num_blocks == 0: return 0.0

        # 理论期望值 (根据 NIST 文档不同 block_size 的期望不同)
        # 这里简化处理，返回实际最长游程长度
        max_run_observed = 0
        for i in range(num_blocks):
            block = bits[i * block_size: (i + 1) * block_size]
            bit_str = ''.join(map(str, block))
            runs = [len(g) for g in re.findall(r'1+', bit_str)]
            if runs:
                max_run_observed = max(max_run_observed, max(runs))

        return float(max_run_observed)

    def _feature_nist_dft(self, bits):
        """The Discrete Fourier Transform Test"""
        if len(bits) < 2: return 0.0, 0.0

        # 转换为 (-1, 1) 序列
        x = 2 * bits - 1
        n = len(x)
        # 执行 FFT
        transform = fft(x)
        # 只取前一半频率
        modulus = np.abs(transform[:n // 2])

        # 计算阈值 (95% 线)
        tau = np.sqrt(n * 0.95)
        # 计算尖峰数量
        count = np.sum(modulus > tau)

        # NIST 统计量
        d = (count - 1.93 * np.sqrt(4.05 * n / 12)) / np.sqrt(n * 0.95 * 0.05)

        # 额外特征：最大幅值
        peak = np.max(modulus) if len(modulus) > 0 else 0

        return float(peak), float(d)

    def _feature_nist_approx_entropy(self, bits, m=2):
        """Approximate Entropy Test"""
        if len(bits) == 0: return 0.0

        n = len(bits)

        # 确保序列是循环的或者足够长
        # 计算 m 和 m+1 阶的频率
        def calc_freq(seq, length):
            counts = Counter()
            seq_str = ''.join(map(str, seq))
            # 滑动窗口
            for i in range(n):
                pattern = seq_str[i:i + length]
                if len(pattern) == length:
                    counts[pattern] += 1
                else:  # 循环处理
                    pattern = seq_str[i:] + seq_str[:length - len(pattern)]
                    counts[pattern] += 1
            return counts

        counts_m = calc_freq(bits, m)
        counts_m1 = calc_freq(bits, m + 1)

        # 计算概率
        N = n
        phi_m = sum((c / N) * math.log(c / N) for c in counts_m.values() if c > 0)
        phi_m1 = sum((c / N) * math.log(c / N) for c in counts_m1.values() if c > 0)

        app_entropy = phi_m - phi_m1
        return float(app_entropy)

    def _feature_nist_maurer(self, bits, L=7, Q=1280):
        """Maurer's Universal Test (Simplified Feature)"""
        if len(bits) < Q + L: return 0.0

        # Q 和 L 参数根据数据长度调整
        K = len(bits) - Q
        # 初始化表
        table = {}
        # 填充初始 Q 块
        for i in range(Q // L):
            block = tuple(bits[i * L: (i + 1) * L])
            table[block] = i * L

        sum_log = 0.0
        for i in range(Q // L, (Q + K) // L):
            block = tuple(bits[i * L: (i + 1) * L])
            if block in table:
                d = i * L - table[block]
                if d > 0:
                    sum_log += math.log(d, 2)
            else:
                sum_log += math.log(i * L, 2)  # 如果未见过，使用位置
            table[block] = i * L  # 更新位置

        # NIST 统计量 (f)
        f = sum_log / (K / L)
        return float(f)

    def _feature_nist_serial(self, bits, m=2):
        """The Serial Test"""
        if len(bits) < m: return 0.0

        n = len(bits)

        # 计算 m, m-1, m-2 阶模式
        def get_psi(data, order):
            counts = Counter()
            for i in range(n):
                pattern = ''.join(map(str, data[i:i + order]))
                if len(pattern) == order:
                    counts[pattern] += 1
                else:
                    # 循环
                    pattern = ''.join(map(str, data[i:] + data[:order - len(pattern)]))
                    counts[pattern] += 1
            total = len(data)
            psi = 0
            for count in counts.values():
                p = count / total
                psi += p * math.log(p) if p > 0 else 0
            return psi * total

        psi_m = get_psi(bits, m)
        psi_m1 = get_psi(bits, m - 1) if m > 1 else 0
        psi_m2 = get_psi(bits, m - 2) if m > 2 else 0

        # Delta 统计量
        delta = psi_m - psi_m1
        return float(delta)

    def _feature_nist_cumsum(self, bits):
        """The Cumulative Sums Test"""
        if len(bits) == 0: return 0.0, 0.0

        x = 2 * bits - 1
        cumsum = np.cumsum(x)
        # 最大值和最小值反映了游走的极端程度
        max_excursion = np.max(cumsum) if len(cumsum) > 0 else 0
        min_excursion = np.min(cumsum) if len(cumsum) > 0 else 0

        return float(max_excursion), float(min_excursion)

    def _feature_nist_runs(self, bits):
        """The Runs Test"""
        if len(bits) == 0: return 0.0

        # 计算游程数 V
        V_n = 1
        for i in range(1, len(bits)):
            if bits[i] != bits[i - 1]:
                V_n += 1

        # NIST 游程统计量公式
        pi = np.sum(bits) / len(bits)
        # 判别式 (V_n - 2n*pi*(1-pi)) / (2n*pi*(1-pi)*sqrt(2pi(1-pi)))
        # 这里我们返回 V_n / n 作为密度特征
        return float(V_n)

    def _feature_binary_matrix_rank(self, bits):
        """Binary Matrix Rank Test (Approximated feature)"""
        # 简单计算比特矩阵的秩（示意）
        # 由于 NIST 要求特定矩阵大小，这里返回一个基于局部相关性的指标
        if len(bits) < 36: return 0.0
        # 取前36位构建 6x6 矩阵
        matrix_size = 6
        total_bits_needed = matrix_size * matrix_size
        if len(bits) >= total_bits_needed:
            mat = np.array(bits[:total_bits_needed]).reshape(matrix_size, matrix_size)
            rank = np.linalg.matrix_rank(mat)
            return float(rank)
        return 0.0

    def _feature_linear_complexity(self, bits):
        """Linear Complexity Test (Simplified)"""
        # 线性复杂度通常使用 Berlekamp-Massey 算法
        # 这里使用一个简化的替代：基于 LZ78 复杂度或直接返回序列长度比例
        # 为了代码简洁，这里返回一个基于重复模式的简单指标
        if len(bits) < 10: return 0.0
        s = ''.join(map(str, bits))
        # 简单的非重叠重复块统计
        block_size = 8
        blocks = [s[i:i + block_size] for i in range(0, len(s) - block_size + 1, block_size)]
        unique_ratio = len(set(blocks)) / len(blocks) if blocks else 1
        return float(unique_ratio)

    # --- 其他特征模块 (游程、FFT、文本) ---

    def _feature_runs_distribution(self, bits):
        if len(bits) == 0:
            return [0.0] * 12

        bit_str = ''.join(map(str, bits))
        runs_ones = [len(g) for g in re.findall(r'1+', bit_str)]
        runs_zeros = [len(g) for g in re.findall(r'0+', bit_str)]

        # 统计 1-10 长度的游程数量
        dist = [0] * 10
        for r in runs_ones + runs_zeros:
            if 1 <= r <= 10:
                dist[r - 1] += 1

        # 长游程趋势 (长度>10的游程数量)
        long_runs = sum(1 for r in runs_ones + runs_zeros if r > 10)

        # 修复错误：使用 len(bits) != 0 替代 bits
        run_ratio = sum(dist) / len(bits) if len(bits) != 0 else 0.0

        return dist + [run_ratio, long_runs]

    def _feature_fft_spectrum(self, bits):
        if len(bits) < 2: return [0.0] * 8

        x = 2 * bits - 1
        n = len(x)
        transform = fft(x)
        magnitude = np.abs(transform[:n // 2])

        # 频带能量
        if len(magnitude) > 3:
            third = len(magnitude) // 3
            low = magnitude[:third]
            mid = magnitude[third:2 * third]
            high = magnitude[2 * third:]

            # 统计特征
            return [
                np.sum(magnitude ** 2),  # 总功率
                np.sum(low ** 2) if len(low) > 0 else 0,
                np.sum(mid ** 2) if len(mid) > 0 else 0,
                np.sum(high ** 2) if len(high) > 0 else 0,
                np.std(magnitude),
                pd.Series(magnitude).skew() if len(magnitude) > 2 else 0,
                pd.Series(magnitude).kurt() if len(magnitude) > 3 else 0,
                np.argmax(magnitude)  # 主导频率位置
            ]
        return [0.0] * 8

    def _feature_text_stats(self, bits, byte_data):
        features = []

        # --- 核心修复：确保 byte_data 是数值类型 ---
        # 将 byte_data 强制转换为 numpy 的 uint8 数组，防止字符串类型错误
        if len(byte_data) > 0:
            byte_array = np.frombuffer(byte_data, dtype=np.uint8)
        else:
            byte_array = np.array([], dtype=np.uint8)

        # 字节熵
        if len(byte_array) > 0:
            byte_counter = Counter(byte_array)
            probs = [count / len(byte_array) for count in byte_counter.values()]
            features.append(shannon_entropy(probs, base=2))
        else:
            features.append(0.0)

        # 比特密度
        features.append(np.mean(bits) if len(bits) > 0 else 0.5)

        # 字节统计
        if len(byte_array) > 0:
            features.append(np.mean(byte_array))
            features.append(np.std(byte_array))

            # 卡方检验
            expected = len(byte_array) / 256
            chi2 = sum((v - expected) ** 2 / expected for v in Counter(byte_array).values()) if expected > 0 else 0
            features.append(chi2)

            # 蒙特卡洛 Pi 估算
            # 简单估算方法
            pairs = [(byte_array[i], byte_array[i + 1]) for i in range(0, len(byte_array) - 2, 2) if
                     len(byte_array) > i + 1]
            inside = 0
            total = len(pairs)
            for x, y in pairs:
                if (x - 128) ** 2 + (y - 128) ** 2 <= 128 ** 2:
                    inside += 1
            pi_est = (4 * inside / total) if total > 0 else 0
            features.append(pi_est)

            # 自相关
            if len(byte_array) > 1:
                mean = np.mean(byte_array)
                auto = np.correlate(byte_array - mean, byte_array - mean, mode='full')
                features.append(
                    float(auto[len(auto) // 2 + 1] / auto[len(auto) // 2]) if auto[len(auto) // 2] != 0 else 0)
            else:
                features.append(0.0)
        else:
            features.extend([0.0, 0.0, 0.0, 0.0, 0.0])

        return features

    # --- 主提取接口 ---

    def extract_features(self, hex_string):
        bits, byte_data = self._bits_from_hex(hex_string)

        all_features = []

        # 1. NIST 特征
        all_features.append(self._feature_nist_block_frequency(bits))
        all_features.append(self._feature_nist_longest_run(bits))

        fft_peak, fft_d = self._feature_nist_dft(bits)
        all_features.append(fft_peak)
        all_features.append(self._feature_nist_approx_entropy(bits))
        all_features.append(self._feature_nist_maurer(bits))
        all_features.append(self._feature_nist_serial(bits))

        cum_max, cum_min = self._feature_nist_cumsum(bits)
        all_features.append(cum_max)
        all_features.append(cum_min)

        all_features.append(self._feature_nist_runs(bits))
        all_features.append(self._feature_binary_matrix_rank(bits))
        all_features.append(fft_d)
        all_features.append(self._feature_linear_complexity(bits))

        # 2. 游程特征
        all_features.extend(self._feature_runs_distribution(bits))

        # 3. FFT 特征
        all_features.extend(self._feature_fft_spectrum(bits))

        # 4. 文本特征
        all_features.extend(self._feature_text_stats(bits, byte_data))

        # 填充或截断以确保维度一致
        target_dim = len(self.feature_names)
        if len(all_features) < target_dim:
            all_features += [0.0] * (target_dim - len(all_features))
        else:
            all_features = all_features[:target_dim]

        return all_features


def main():
    # 读取你的数据集
    try:
        df_raw = pd.read_csv('encrypted_data_variable_len.csv')
        print(f"加载数据成功，共 {len(df_raw)} 条记录")
    except FileNotFoundError:
        print("错误：未找到 csv= 文件。请确保文件在当前目录。")
        return

    extractor = CryptoFeatureExtractor()
    feature_matrix = []

    for index, row in df_raw.iterrows():
        if index % 1000 == 0:
            print(f"处理进度: {index}/{len(df_raw)}")
        feats = extractor.extract_features(row['ciphertext'])
        feature_matrix.append(feats)

    # 创建结果 DataFrame
    df_result = pd.DataFrame(feature_matrix, columns=extractor.feature_names)

    # 保留原始 Label (如果存在)
    if 'label' in df_raw.columns:
        df_result['label'] = df_raw['label']

    # 保存结果
    df_result.to_csv('encrypted_data_nist_features.csv', index=False)
    print(f"特征提取完成！特征维度: {df_result.shape[1]}")
    print(f"保存为: encrypted_data_nist_features.csv")


if __name__ == "__main__":
    main()