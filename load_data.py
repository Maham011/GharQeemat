
#Person 1
import kagglehub
import pandas as pd
import os
import glob


# STEP 1: Download the dataset from Kaggle

def load_data():

    print("Downloading GharQeemat dataset...")

    dataset_path = kagglehub.dataset_download(
        "isapakistan/forcasting-real-estate-lstm"
    )

    print("Dataset downloaded successfully!")
    print("Dataset location:", dataset_path)


    # STEP 2: Find CSV files inside the downloaded folder

    csv_files = glob.glob(
        os.path.join(dataset_path, "**", "*.csv"),
        recursive=True
    )

    if not csv_files:
        raise FileNotFoundError(
            "No CSV file was found in the downloaded dataset."
        )

    print("CSV files found:", csv_files)


    # STEP 3: Load the first CSV file

    df = pd.read_csv(csv_files[0])

    return df


# STEP 4: Run the function when this file is executed

if __name__ == "__main__":

    df = load_data()

    print("\nFirst five rows:")
    print(df.head())

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nDataset information:")
    df.info()

    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nProperty purposes:")
    print(df["purpose"].value_counts())
