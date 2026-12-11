import os
import shutil

import matplotlib.pyplot as plt
import pandas as pd
import requests
import tiktoken
from transformers import AutoTokenizer

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_DIR = "data/flores200_dataset"
CHART_MODEL = "Qwen 2.5"

TIKTOKEN_MODELS = {
    "GPT-4": "cl100k_base",
    "GPT-4o": "o200k_base",
}
HF_MODELS = {
    "Qwen 2.5": "Qwen/Qwen2.5-7B-Instruct",
    "Mistral 7B": "mistralai/Mistral-7B-v0.1",
    "BLOOM": "bigscience/bloom",
}


# downloads and unpacks flores the first time after that the folder is already there
def download_flores():
    #if it already exists stop
    if os.path.exists(FLORES_DIR):
        return

    #get the data object from the url
    response = requests.get(FLORES_URL)

    #wtote it to a file
    with open("flores200_dataset.tar.gz", "wb") as f:
        f.write(response.content)
    #unpacks the arcgive
    shutil.unpack_archive("flores200_dataset.tar.gz", "data")




# reads all language files into one table one row per sentence
# the file name says the language and the script ( ex ron_Latn
def read_flores():

    rows=[]
    #for each filename in the list of all file names in flores devtest folder
    for file in sorted(os.listdir(FLORES_DIR + "/devtest")):

        #take the code name of the folder and split name in two vars
        code= file.split(".")[0]

        language, script = code.split("_")



        with open(f"{FLORES_DIR}/devtest/{file}", encoding="utf-8") as f:
            #make a row for each line in a file
            lines = f.read().splitlines()
            for i in range(len(lines)):
                rows.append([code, language, script, i, lines[i]])
    #table of every line of all files
    return pd.DataFrame(rows, columns=["code", "language", "script", "sentence", "text"])


# counts the tokens of each sentence with every tokenizer
def add_token_counts(df):
    df = df.copy()

    for name, encoding in TIKTOKEN_MODELS.items():

        #loads tokenizer
        tokenizer = tiktoken.get_encoding(encoding)
        counts = []
        #coount tokens in each sentence
        for text in df["text"]:
            tokens = tokenizer.encode(text)
            counts.append(len(tokens))
        df[name] = counts

    for name, repo in HF_MODELS.items():
        #loads tokenizer
        tokenizer=AutoTokenizer.from_pretrained(repo)
        counts= []

        for text in df["text"]:
            #add special tokens tells hugging face to not add its usual special tokens around tokens
            tokens = tokenizer.encode(text,add_special_tokens=False)
            counts.append(len(tokens))
        df[name]=counts
    return df


# adds up the tokens per language and divides by english this is the token ratio
def compute_token_ratio(df):
    models = list(TIKTOKEN_MODELS) + list(HF_MODELS)

    # puts all rows with the same code together keeps only the tokenenizer columns
    #and adds up their tokens, for every tokenizer
    #table goes from one row per sentence to one row per language
    totals= df.groupby(["code", "language", "script"])[models].sum().reset_index()

    #select the english row
    english = totals[totals["code"] == "eng_Latn"][models].iloc[0]

    #melt so now there is a tokenizer column and tokens column
    ratios=totals.melt(id_vars=["code", "language", "script"],
                         var_name="tokenizer", value_name="tokens")

    #each token number is divided by the token number from ensglish corresponding to taht tokenizer
    ratios["token_ratio"] =ratios["tokens"]/ratios["tokenizer"].map(english)
    return ratios


# checks on the data
def sanity_check(df):
    print(df.head())
    print("shape:", df.shape)

    print(df.dtypes)
    print(df.describe())
    print("missing:", df.isna().sum().sum())
    print("duplicates:", df.duplicated().sum())


# bar chart of the medin token ratio for each tokenizer
def plot_median_ratio(ratios):
    medians= ratios.groupby("tokenizer", sort=False)["token_ratio"].median()
    medians.plot(kind="bar", title="Median token ratio per tokenizer",
                 ylabel="tokens compared to English", rot=0)
    plt.savefig("results/median_ratio.png", bbox_inches="tight")


# bar chart of the  languages that need the most tokens
def plot_most_expensive(ratios,model):
    df = ratios[ratios["tokenizer"] == model].nlargest(20, "token_ratio")

    df.plot(kind="bar", x="code", y="token_ratio", title=f"most expensive languages ({model})",
            ylabel="tokens compared to English", legend=False)
    plt.savefig("results/most_expensive.png",bbox_inches="tight")


if __name__ == "__main__":
    download_flores()
    sentences = read_flores()
    sanity_check(sentences)



    counts = add_token_counts(sentences)
    ratios = compute_token_ratio(counts)
    sanity_check(ratios)


    ratios.to_csv("results/token_ratio.csv", index=False)
    plot_median_ratio(ratios)
    plot_most_expensive(ratios, CHART_MODEL)
