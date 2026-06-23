#!/usr/bin/env python3
"""多线程并行下载MobileSAM - 谁快用谁"""

import urllib.request
import threading
import time
import os
import sys

# 多个下载源
DOWNLOAD_SOURCES = [
    ("GitHub Raw", "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"),
    ("HuggingFace", "https://huggingface.co/dhkim2810/MobileSAM/resolve/main/mobile_sam.pt"),
    ("GitHub Release", "https://github.com/ChaoningZhang/MobileSAM/releases/download/v1.0/mobile_sam.pt"),
]

OUTPUT_FILE = "mobile_sam.pt"
completed = threading.Event()
winner = None

def download_from_source(name, url, output_path):
    global winner
    temp_file = f"{output_path}.{name.replace(' ', '_')}.tmp"

    try:
        print(f"[{name}] 开始下载...")

        def show_progress(block_num, block_size, total_size):
            if completed.is_set():
                raise Exception("Another source finished first")
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(downloaded * 100 / total_size, 100)
                mb_downloaded = downloaded / 1024 / 1024
                mb_total = total_size / 1024 / 1024
                sys.stdout.write(f"\r[{name}] {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)")
                sys.stdout.flush()

        urllib.request.urlretrieve(url, temp_file, show_progress)

        if not completed.is_set():
            # 验证文件大小
            size = os.path.getsize(temp_file)
            if size > 30_000_000:  # 至少30MB
                completed.set()
                winner = name
                os.rename(temp_file, output_path)
                print(f"\n[{name}] ✅ 下载成功! 文件大小: {size/1024/1024:.1f} MB")
                return True
            else:
                print(f"\n[{name}] ❌ 文件太小: {size/1024/1024:.1f} MB")
                os.remove(temp_file)
        else:
            # 其他源已完成，删除临时文件
            os.remove(temp_file)

    except Exception as e:
        print(f"\n[{name}] ❌ 失败: {str(e)[:50]}")
        if os.path.exists(temp_file):
            os.remove(temp_file)

    return False

def main():
    print("=" * 60)
    print("并行下载 MobileSAM 权重文件")
    print("=" * 60)

    # 清理旧文件
    if os.path.exists(OUTPUT_FILE):
        os.remove(OUTPUT_FILE)

    # 创建线程
    threads = []
    for name, url in DOWNLOAD_SOURCES:
        t = threading.Thread(target=download_from_source, args=(name, url, OUTPUT_FILE))
        t.daemon = True
        threads.append(t)

    # 启动所有线程
    start_time = time.time()
    for t in threads:
        t.start()

    # 等待完成或超时（5分钟）
    timeout = 300
    elapsed = 0
    while elapsed < timeout and not completed.is_set():
        time.sleep(1)
        elapsed = time.time() - start_time

    if completed.is_set():
        elapsed_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"✅ 下载完成！获胜者: {winner}")
        print(f"⏱️  耗时: {elapsed_time:.1f}秒")
        print(f"{'='*60}")

        # 验证文件
        import torch
        try:
            torch.load(OUTPUT_FILE, map_location='cpu')
            print("✅ 模型文件验证通过，可以正常加载")
            return 0
        except:
            print("❌ 文件验证失败")
            return 1
    else:
        print(f"\n❌ 所有下载源都失败了")
        return 1

if __name__ == '__main__':
    sys.exit(main())
