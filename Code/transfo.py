import pandas as pd

# Fichiers
INPUT_FILE = "test_predictions.csv"
OUTPUT_FILE = "submission.csv"

# Lecture
df = pd.read_csv(INPUT_FILE)

# Extraction vid_id sans extension
df["video_id"] = df["video_path"].str.replace(".mp4", "", regex=False)

# Conversion label
df["label"] = df["prediction"].map({
    "pos": 1,
    "neg": 0
})

# Sélection du format final
submission = df[["video_id", "label"]]

# Sauvegarde
submission.to_csv(OUTPUT_FILE, index=False)

print("✅ Fichier de soumission généré :", OUTPUT_FILE)
print(submission.head())
