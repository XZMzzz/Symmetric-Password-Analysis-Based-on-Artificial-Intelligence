import csv
import random
import secrets
from Crypto.Cipher import AES, DES


def encrypt_vigenere(data: bytes, key: bytes) -> bytes:
    """使用维吉尼亚密码加密字节数据（流密码特性：长度不变）"""
    return bytes((d + key[i % len(key)]) % 256 for i, d in enumerate(data))


def generate_random_plaintext(min_len=10, max_len=100) -> bytes:
    """生成随机长度的随机明文，模拟真实数据"""
    length = random.randint(min_len, max_len)
    # 生成随机字节作为明文
    return secrets.token_bytes(length)


def main():
    # 1. 定义算法配置
    # 注意：这里不再设定 TARGET_LEN
    algorithms = {
        "Vigenere": {
            "func": encrypt_vigenere,
            "key_length": 8,
            "label": 0,
            "mode": "stream"  # 标记为流模式，无需块填充
        },
        "AES": {
            "func": lambda pt, key: AES.new(key, AES.MODE_ECB).encrypt(pt),
            "key_length": 16,
            "label": 1,
            "mode": "block"  # 标记为块模式，需要块填充
        },
        "DES": {
            "func": lambda pt, key: DES.new(key, DES.MODE_ECB).encrypt(pt),
            "key_length": 8,
            "label": 2,
            "mode": "block"
        }
    }

    results = []
    num_samples_per_algorithm = 30000

    for alg_name, config in algorithms.items():
        print(f"正在生成 {alg_name} 算法的 {num_samples_per_algorithm} 个样本...")

        for _ in range(num_samples_per_algorithm):
            # 1. 生成随机长度的明文 (模拟真实世界的变长数据)
            # 如果想测试特定明文，也可以改回固定的 plain_text
            current_plain = generate_random_plaintext(min_len=1, max_len=80)

            # 2. 生成随机密钥
            key = secrets.token_bytes(config["key_length"])

            # 3. 处理填充与加密
            if config["mode"] == "block":
                # AES/DES 需要 PKCS7 填充
                block_size = AES.block_size if alg_name == "AES" else DES.block_size
                padding_len = block_size - (len(current_plain) % block_size)
                # 构造填充后的明文
                current_plain_padded = current_plain + bytes([padding_len] * padding_len)

                # 加密
                ciphertext = config["func"](current_plain_padded, key)
            else:
                # Vigenère 直接加密，密文长度 = 明文长度
                ciphertext = config["func"](current_plain, key)

            # 4. 保存结果 (不再进行 pad_or_truncate 操作)
            results.append({
                "ciphertext": ciphertext.hex(),
                "label": config["label"]
            })

    # 5. 打乱并保存
    print("正在打乱数据顺序...")
    random.shuffle(results)

    output_file = "encrypted_data_variable_len.csv"
    print(f"正在将结果写入 {output_file} ...")

    # 统计长度分布（可选）
    lengths = [len(bytes.fromhex(r['ciphertext'])) for r in results]
    print(f"生成的密文长度范围: {min(lengths)} - {max(lengths)} 字节")

    with open(output_file, mode='w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['ciphertext', 'label']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    print(f"数据生成完毕！总共 {len(results)} 条记录已保存至 {output_file}")


if __name__ == "__main__":
    main()