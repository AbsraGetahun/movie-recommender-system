# MovieLens Dataset Downloader
# Simple version - less can go wrong

import urllib.request
import zipfile
import os
import time

print("=" * 50)
print("MOVIELENS 100K DATASET DOWNLOADER")
print("=" * 50)

# Create data folder
if not os.path.exists("data"):
    os.makedirs("data")
    print("✅ Created 'data' folder")

# Download
url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
filename = "data/ml-100k.zip"

print(f"\n📥 Downloading dataset...")
print(f"   From: {url}")
print(f"   To: {filename}")

try:
    urllib.request.urlretrieve(url, filename)
    print("✅ Download complete!")
    
    # Extract
    print("\n📦 Extracting files...")
    with zipfile.ZipFile(filename, 'r') as zip_ref:
        zip_ref.extractall("data/")
    
    print("✅ Extraction complete!")
    
    # Show what we got
    print("\n📁 Files downloaded:")
    base_path = "data/ml-100k"
    files = os.listdir(base_path)
    for file in files:
        if file.endswith('.txt') or file.endswith('.data'):
            size = os.path.getsize(f"{base_path}/{file}")
            print(f"   📄 {file} ({size:,} bytes)")
    
    print(f"\n🎉 Ready! {len(files)} files available in 'data/ml-100k/'")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("Please check your internet connection and try again.")