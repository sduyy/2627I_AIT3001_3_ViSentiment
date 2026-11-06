import os
from datasets import load_dataset
import pandas as pd
from collections import Counter

SAVE_DIR = "./data"
os.makedirs(SAVE_DIR, exist_ok=True)

def stat_uit_vsfc():
    print("1. Đang tải và thống kê UIT-VSFC...")
    ds = load_dataset("uitnlp/vietnamese_students_feedback")
    
    label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
    stats = []
    
    for split in ["train", "validation", "test"]:
        df = ds[split].to_pandas()
        os.makedirs(f"{SAVE_DIR}/uit_vsfc", exist_ok=True)
        df.to_csv(f"{SAVE_DIR}/uit_vsfc/{split}.csv", index=False)
        
        counts = Counter(df["sentiment"])
        total = len(df)
        stats.append({
            "Split": split.capitalize(),
            "Total": total,
            "Negative (0)": f"{counts[0]} ({counts[0]/total*100:.1f}%)",
            "Neutral (1)": f"{counts[1]} ({counts[1]/total*100:.1f}%)",
            "Positive (2)": f"{counts[2]} ({counts[2]/total*100:.1f}%)",
            "Avg Words/Sent": f"{df['sentence'].apply(lambda x: len(x.split())).mean():.1f}"
        })
        
    print(pd.DataFrame(stats).to_markdown(index=False))


def stat_uit_visfd():
    print("2. Đang tải và thống kê UIT-ViSFD...")
    ds = load_dataset("visolex/ViSFD")
    
    stats = []
    for split in ds.keys():
        df = ds[split].to_pandas()
        os.makedirs(f"{SAVE_DIR}/uit_visfd", exist_ok=True)
        df.to_csv(f"{SAVE_DIR}/uit_visfd/{split}.csv", index=False)
        
        text_col = "comment" if "comment" in df.columns else df.columns[1]
        stats.append({
            "Split": split.capitalize(),
            "Total Samples": len(df),
            "Avg Words/Comment": f"{df[text_col].astype(str).apply(lambda x: len(x.split())).mean():.1f}"
        })
        
    print(pd.DataFrame(stats).to_markdown(index=False))


def stat_vlsp_sentiment():
    print("3. Đang tải và thống kê VLSP Sentiment (VLSP 2018 ABSA Restaurant)...")
    ds = load_dataset("visolex/VLSP2018-ABSA-Restaurant")
    
    stats = []
    for split in ds.keys():
        df = ds[split].to_pandas()
        os.makedirs(f"{SAVE_DIR}/vlsp2018_absa", exist_ok=True)
        df.to_csv(f"{SAVE_DIR}/vlsp2018_absa/{split}.csv", index=False)
        
        stats.append({
            "Split": split.capitalize(),
            "Total Samples": len(df),
            "Columns": ", ".join(df.columns[:4]) + "..."
        })
        
    print(pd.DataFrame(stats).to_markdown(index=False))

if __name__ == "__main__":
    stat_uit_vsfc()
    stat_uit_visfd()
    stat_vlsp_sentiment()
    print(f"\nToàn bộ dữ liệu CSV đã được lưu tại: {os.path.abspath(SAVE_DIR)}")
