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
    增强版密文特征提取器：融合 NIST 统计量、游程、FFT、填充感知和加密算法特异性特征。
    """

    def __init__(self):
        self.feature_names = self._generate_feature_names()

    def _generate_feature_names(self):
        features = []

        # 1. 原始 NIST 特征
        nist_features = [
            'nist_block_freq_stat',
            'nist_long_run_stat',
            'nist_fft_peak',
            'nist_app_entropy',
            'nist_maurer_stat',
            'nist_serial_delta',
            'nist_cumsum_max',
            'nist_cumsum_min',
            'nist_runs_stat',
            'nist_rank_stat',
            'nist_dft_stat',
            'nist_complexity_stat'
        ]
        features.extend(nist_features)

        # 2. 游程分布特征
        for i in range(1, 11):
            features.append(f'run_len_{i}')
        features.extend(['run_ratio', 'long_run_tendency'])

        # 3. FFT 特征
        features.extend(['fft_power_total', 'fft_power_low', 'fft_power_mid', 'fft_power_high'])
        features.extend(['fft_std', 'fft_skew', 'fft_kurtosis', 'fft_dominant_freq'])

        # 4. 基础文本与统计特征
        features.extend(['byte_entropy', 'bit_density', 'byte_mean', 'byte_std'])
        features.extend(['chi_square', 'monte_carlo_pi', 'serial_correlation'])

        # === 新增特征 ===
        # 5. AES/DES 特异性特征
        features.extend([
            'cipher_length',  # 密文总长度 (原生特征)
            'len_mod_8',      # 长度 % 8
            'len_mod_16',     # 长度 % 16
            'pkcs7_padding_byte', # 最后一个字节（填充字节）
            'has_full_pkcs7_pad_8', # 是否有完整的 8 字节填充块
            'has_full_pkcs7_pad_16',# 是否有完整的 16 字节填充块
            'nist_block_freq_var', # 块内频数方差 (新)
            'nist_block_freq_chi2_per_block', # 每块卡方值 (新)
            'autocorr_lag_4', # 滞后 4 的自相关 (新)
            'autocorr_lag_8',# 滞后 8 的自相关 (新)
            'autocorr_lag_16',# 滞后 16 的自相关 (新)
            'byte_diff_entropy', # 字节差分熵 (新)
            'byte_diff_mean',    # 字节差分均值 (新)
        ])

        return features

    def _bits_from_hex(self, hex_str):
        """Hex字符串转比特流"""
        try:
            clean_hex = hex_str.strip().lower().replace(' ', '')
            clean_hex = re.sub(r'0{4,}$', '', clean_hex)
            byte_data = bytes.fromhex(clean_hex)
            bits = []
            for byte in byte_data:
                bits.extend([int(b) for b in f"{byte:08b}"])
            return np.array(bits, dtype=int), byte_data
        except:
            return np.array([], dtype=int), b''

    # --- 原始 NIST 特征提取函数保持不变 ---
    def _feature_nist_block_frequency(self, bits, num_blocks=10):
        if len(bits) == 0: return 0.0
        n = len(bits)
        block_size = n // num_blocks
        if block_size == 0: return 0.0

        proportions = []
        for i in range(num_blocks):
            block = bits[i * block_size: (i + 1) * block_size]
            pi = np.sum(block) / block_size
            proportions.append(pi)

        chi2 = 4 * block_size * sum((p - 0.5) ** 2 for p in proportions)
        return float(chi2)

    def _feature_nist_longest_run(self, bits):
        if len(bits) < 128: return 0.0
        if len(bits) >= 750000:
            block_size = 10000
        elif len(bits) >= 6272:
            block_size = 128
        else:
            block_size = 8

        num_blocks = len(bits) // block_size
        if num_blocks == 0: return 0.0

        max_run_observed = 0
        for i in range(num_blocks):
            block = bits[i * block_size: (i + 1) * block_size]
            bit_str = ''.join(map(str, block))
            runs = [len(g) for g in re.findall(r'1+', bit_str)]
            if runs:
                max_run_observed = max(max_run_observed, max(runs))
        return float(max_run_observed)

    def _feature_nist_dft(self, bits):
        if len(bits) < 2: return 0.0, 0.0
        x = 2 * bits - 1
        n = len(x)
        transform = fft(x)
        modulus = np.abs(transform[:n // 2])

        tau = np.sqrt(n * 0.95)
        count = np.sum(modulus > tau)
        d = (count - 1.93 * np.sqrt(4.05 * n / 12)) / np.sqrt(n * 0.95 * 0.05)
        peak = np.max(modulus) if len(modulus) > 0 else 0
        return float(peak), float(d)

    def _feature_nist_approx_entropy(self, bits, m=2):
        if len(bits) == 0: return 0.0
        n = len(bits)

        def calc_freq(seq, length):
            counts = Counter()
            seq_str = ''.join(map(str, seq))
            for i in range(n):
                pattern = seq_str[i:i + length]
                if len(pattern) == length:
                    counts[pattern] += 1
                else:
                    pattern = seq_str[i:] + seq_str[:length - len(pattern)]
                    counts[pattern] += 1
            return counts

        counts_m = calc_freq(bits, m)
        counts_m1 = calc_freq(bits, m + 1)

        N = n
        phi_m = sum((c / N) * math.log(c / N) for c in counts_m.values() if c > 0)
        phi_m1 = sum((c / N) * math.log(c / N) for c in counts_m1.values() if c > 0)
        app_entropy = phi_m - phi_m1
        return float(app_entropy)

    def _feature_nist_maurer(self, bits, L=7, Q=1280):
        if len(bits) < Q + L: return 0.0
        K = len(bits) - Q
        table = {}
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
                sum_log += math.log(i * L, 2)
            table[block] = i * L

        f = sum_log / (K / L)
        return float(f)

    def _feature_nist_serial(self, bits, m=2):
        if len(bits) < m: return 0.0
        n = len(bits)

        def get_psi(data, order):
            counts = Counter()
            for i in range(n):
                pattern = ''.join(map(str, data[i:i + order]))
                if len(pattern) == order:
                    counts[pattern] += 1
                else:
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
        delta = psi_m - psi_m1
        return float(delta)

    def _feature_nist_cumsum(self, bits):
        if len(bits) == 0: return 0.0, 0.0
        x = 2 * bits - 1
        cumsum = np.cumsum(x)
        max_excursion = np.max(cumsum) if len(cumsum) > 0 else 0
        min_excursion = np.min(cumsum) if len(cumsum) > 0 else 0
        return float(max_excursion), float(min_excursion)

    def _feature_nist_runs(self, bits):
        if len(bits) == 0: return 0.0
        V_n = 1
        for i in range(1, len(bits)):
            if bits[i] != bits[i - 1]:
                V_n += 1
        return float(V_n)

    def _feature_binary_matrix_rank(self, bits):
        if len(bits) < 36: return 0.0
        matrix_size = 6
        total_bits_needed = matrix_size * matrix_size
        if len(bits) >= total_bits_needed:
            mat = np.array(bits[:total_bits_needed]).reshape(matrix_size, matrix_size)
            rank = np.linalg.matrix_rank(mat)
            return float(rank)
        return 0.0

    def _feature_linear_complexity(self, bits):
        if len(bits) < 10: return 0.0
        s = ''.join(map(str, bits))
        block_size = 8
        blocks = [s[i:i + block_size] for i in range(0, len(s) - block_size + 1, block_size)]
        unique_ratio = len(set(blocks)) / len(blocks) if blocks else 1
        return float(unique_ratio)

    # --- 其他原始特征 ---
    def _feature_runs_distribution(self, bits):
        if len(bits) == 0: return [0.0] * 12
        bit_str = ''.join(map(str, bits))
        runs_ones = [len(g) for g in re.findall(r'1+', bit_str)]
        runs_zeros = [len(g) for g in re.findall(r'0+', bit_str)]

        dist = [0] * 10
        for r in runs_ones + runs_zeros:
            if 1 <= r <= 10:
                dist[r - 1] += 1
        long_runs = sum(1 for r in runs_ones + runs_zeros if r > 10)
        run_ratio = sum(dist) / len(bits) if len(bits) != 0 else 0.0
        return dist + [run_ratio, long_runs]

    def _feature_fft_spectrum(self, bits):
        if len(bits) < 2: return [0.0] * 8
        x = 2 * bits - 1
        n = len(x)
        transform = fft(x)
        magnitude = np.abs(transform[:n // 2])

        if len(magnitude) > 3:
            third = len(magnitude) // 3
            low = magnitude[:third]
            mid = magnitude[third:2 * third]
            high = magnitude[2 * third:]
            return [
                np.sum(magnitude ** 2),
                np.sum(low ** 2) if len(low) > 0 else 0,
                np.sum(mid ** 2) if len(mid) > 0 else 0,
                np.sum(high ** 2) if len(high) > 0 else 0,
                np.std(magnitude),
                pd.Series(magnitude).skew() if len(magnitude) > 2 else 0,
                pd.Series(magnitude).kurt() if len(magnitude) > 3 else 0,
                np.argmax(magnitude)
            ]
        return [0.0] * 8

    def _feature_text_stats(self, bits, byte_data):
        features = []
        if len(byte_data) > 0:
            byte_array = np.frombuffer(byte_data, dtype=np.uint8)
        else:
            byte_array = np.array([], dtype=np.uint8)

        if len(byte_array) > 0:
            byte_counter = Counter(byte_array)
            probs = [count / len(byte_array) for count in byte_counter.values()]
            features.append(shannon_entropy(probs, base=2))
        else:
            features.append(0.0)

        features.append(np.mean(bits) if len(bits) > 0 else 0.5)

        if len(byte_array) > 0:
            features.append(np.mean(byte_array))
            features.append(np.std(byte_array))

            expected = len(byte_array) / 256
            chi2 = sum((v - expected) ** 2 / expected for v in Counter(byte_array).values()) if expected > 0 else 0
            features.append(chi2)

            pairs = [(byte_array[i], byte_array[i + 1]) for i in range(0, len(byte_array) - 2, 2) if
                     len(byte_array) > i + 1]
            inside = 0
            total = len(pairs)
            for x, y in pairs:
                if (x - 128) ** 2 + (y - 128) ** 2 <= 128 ** 2:
                    inside += 1
            pi_est = (4 * inside / total) if total > 0 else 0
            features.append(pi_est)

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

    # --- 修复后的 AES/DES 特异性特征函数 ---
    def _feature_aes_des_specific(self, hex_string, byte_data):
        features = []
        length = len(byte_data)
        features.append(length) # cipher_length
        features.append(length % 8) # len_mod_8
        features.append(length % 16) # len_mod_16

        # 填充感知
        if length > 0:
            last_byte = byte_data[-1]
            features.append(last_byte) # pkcs7_padding_byte

            # 检查是否有完整的填充块 (8字节)
            if length >= 8 and all(b == 8 for b in byte_data[-8:]):
                features.append(1.0)
            else:
                features.append(0.0)

            # 检查是否有完整的填充块 (16字节)
            if length >= 16 and all(b == 16 for b in byte_data[-16:]):
                features.append(1.0)
            else:
                features.append(0.0)
        else:
            features.extend([0, 0, 0])

        # 增强的块内频数测试 (使用块大小相关的参数)
        bits, _ = self._bits_from_hex(hex_string)
        if len(bits) > 0:
            # 使用 8 位或 16 位作为块大小，或根据总长度调整
            effective_block_size = 16 if length >= 16 else 8
            num_blocks = max(1, len(bits) // effective_block_size)
            if num_blocks > 1:
                proportions = []
                for i in range(num_blocks):
                    block_start = i * effective_block_size
                    block_end = min((i + 1) * effective_block_size, len(bits))
                    block = bits[block_start:block_end]
                    pi = np.sum(block) / len(block) if len(block) > 0 else 0.5
                    proportions.append(pi)
                var = np.var(proportions) if len(proportions) > 1 else 0.0
                chi2_per_block = [4 * effective_block_size * (p - 0.5) ** 2 for p in proportions]
                avg_chi2 = np.mean(chi2_per_block)
            else:
                var = 0.0
                avg_chi2 = 0.0
        else:
            var = 0.0
            avg_chi2 = 0.0

        features.append(var) # nist_block_freq_var
        features.append(avg_chi2) # nist_block_freq_chi2_per_block

        # 自相关 (周期性检测)
        # **关键修复：将 byte_data 转换为数值数组**
        if len(byte_data) > 0:
            byte_array = np.frombuffer(byte_data, dtype=np.uint8)
        else:
            byte_array = np.array([], dtype=np.uint8)

        if len(byte_array) > 16: # 检查转换后的数组长度
            # 滞后 4
            lag4_corr = np.corrcoef(byte_array[:-4], byte_array[4:])[0, 1] if len(byte_array) > 4 else 0
            # 滞后 8
            lag8_corr = np.corrcoef(byte_array[:-8], byte_array[8:])[0, 1] if len(byte_array) > 8 else 0
            # 滞后 16
            lag16_corr = np.corrcoef(byte_array[:-16], byte_array[16:])[0, 1] if len(byte_array) > 16 else 0
        else:
            lag4_corr = lag8_corr = lag16_corr = 0.0

        features.append(lag4_corr) # autocorr_lag_4
        features.append(lag8_corr) # autocorr_lag_8
        features.append(lag16_corr) # autocorr_lag_16

        # 字节差分特征
        if len(byte_array) > 1: # 使用转换后的数组
            diff = np.diff(byte_array) # 使用 byte_array 而不是 byte_data
            diff_entropy = shannon_entropy(list(Counter(diff).values()), base=2)
            diff_mean = np.mean(diff)
        else:
            diff_entropy = 0.0
            diff_mean = 0.0

        features.append(diff_entropy) # byte_diff_entropy
        features.append(diff_mean)    # byte_diff_mean

        return features

    # --- 主提取接口 ---
    def extract_features(self, hex_string):
        bits, byte_data = self._bits_from_hex(hex_string)

        all_features = []

        # 1. 原始 NIST 特征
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

        # 5. AES/DES 特异性特征
        all_features.extend(self._feature_aes_des_specific(hex_string, byte_data))

        # 填充或截断
        target_dim = len(self.feature_names)
        if len(all_features) < target_dim:
            all_features += [0.0] * (target_dim - len(all_features))
        else:
            all_features = all_features[:target_dim]

        return all_features


def main():
    try:
        df_raw = pd.read_csv('encrypted_data_variable_len.csv')
        print(f"加载数据成功，共 {len(df_raw)} 条记录")
    except FileNotFoundError:
        print("错误：未找到 'encrypted_data_variable_len.csv' 文件。请确保文件在当前目录。")
        return

    extractor = CryptoFeatureExtractor()
    feature_matrix = []

    for index, row in df_raw.iterrows():
        if index % 1000 == 0:
            print(f"处理进度: {index}/{len(df_raw)}")
        feats = extractor.extract_features(row['ciphertext'])
        feature_matrix.append(feats)

    df_result = pd.DataFrame(feature_matrix, columns=extractor.feature_names)
    if 'label' in df_raw.columns:
        df_result['label'] = df_raw['label']

    df_result.to_csv('encrypted_data_enhanced_features.csv', index=False)
    print(f"增强特征提取完成！特征维度: {df_result.shape[1]}")
    print(f"保存为: encrypted_data_enhanced_features.csv")


if __name__ == "__main__":
    main()