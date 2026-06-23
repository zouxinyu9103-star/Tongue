#!/usr/bin/env python3
"""从可用镜像下载MobileSAM权重"""

import urllib.request
import sys

urls = [
    "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt",
    "https://huggingface.co/dhkim2810/MobileSAM/resolve/main/mobile_sam.pt",
]

def download_file(url, output_path):
    """下载文件并显示进度"""
    print(f"正在从 {url} 下载...")

    def show_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(downloaded * 100 / total_size, 100)
            mb_downloaded = downloaded / 1024 / 1024
            mb_total = total_size / 1024 / 1024
            sys.stdout.write(f"\r进度: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)")
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, output_path, show_progress)
        print("\n✅ 下载完成")
        return True
    except Exception as e:
        print(f"\n❌ 下载失败: {e}")
        return False

if __name__ == '__main__':
    output = 'mobile_sam.pt'

    for url in urls:
        if download_file(url, output):
            # 验证文件
            import os
            size = os.path.getsize(output)
            print(f"文件大小: {size / 1024 / 1024:.1f} MB")
            if size > 1_000_000:  # 至少1MB
                print("✅ 文件验证通过")
                sys.exit(0)
            else:
                print("❌ 文件太小，可能下载不完整")
                os.remove(output)

    print("❌ 所有下载源都失败了")
    sys.exit(1)
