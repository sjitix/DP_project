import unicodedata

import matplotlib.pyplot as plt
import pandas as pd
import tiktoken
from transformers import AutoTokenizer

from token_counts import HF_MODELS, TIKTOKEN_MODELS, sanity_check

# the 5 wrting systems with the biggest share of the vocabularies get their own colour in the chart
# the rest is shown as other
MAIN_SYSTEMS = ["LATIN", "CJK", "CYRILLIC", "ARABIC", "DEVANAGARI"]

# the script of every language is in its flores code (ex: Latn in ron_Latn)
# this is the unicode name of each script so the languages get the same names as the tokens

SCRIPTS = {
    "Arab": "ARABIC", "Armn": "ARMENIAN", "Beng": "BENGALI", "Cyrl": "CYRILLIC", "Deva": "DEVANAGARI",
    "Ethi": "ETHIOPIC", "Geor": "GEORGIAN", "Grek": "GREEK", "Gujr": "GUJARATI", "Guru": "GURMUKHI",
    "Hang": "HANGUL", "Hans": "CJK", "Hant": "CJK", "Hebr": "HEBREW", "Jpan": "CJK",
    "Khmr": "KHMER", "Knda": "KANNADA", "Laoo": "LAO", "Latn": "LATIN", "Mlym": "MALAYALAM",
    "Mymr": "MYANMAR", "Olck": "OL", "Orya": "ORIYA", "Sinh": "SINHALA", "Taml": "TAMIL",
    "Telu": "TELUGU", "Tfng": "TIFINAGH", "Thai": "THAI", "Tibt": "TIBETAN",
}


# every letter has a unicode name that starts with its writing system ex LATIN SMALL LETTER A
# so the writing system of a token is the first word of the name of its first letter
#this function outputs the writing system of a token(evaluates that at the first letter)
def writing_system(token):
    for char in token:
        #checks if character is a letter
        if char.isalpha():
            #looks up oficial unicode name of that letter,
            # unknown is output if letter hasno name
            name= unicodedata.name(char, "UNKNOWN")
            words = name.split()
            return words[0]
    return "NO LETTERS"


# gets every token of a vocabulary as texts
#because initial tokenizers store tokens as either numbers or byte valus
# and returns a list of tokens in letters
def read_vocabulary(name):
    tokens = []

    if name in TIKTOKEN_MODELS:

       #loads the tokenizer for the model
        tokenizer= tiktoken.get_encoding(TIKTOKEN_MODELS[name])
        #for each tokn transformed into its byte value,
        #append its decoded value
        for token in tokenizer.token_byte_values():
            #when some bytes dont form a charcter they are skipped
            tokens.append(token.decode("utf-8", errors="ignore"))
    #if its huggingface model
    else:
        #load tokenizer and again decode every token and append to the list
        tokenizer= AutoTokenizer.from_pretrained(HF_MODELS[name])
        for i in range(len(tokenizer)):
            tokens.append(tokenizer.decode([i], skip_special_tokens =True))

    return tokens


# counts for every tokenizer how many tokens of its vocabulary belong to each writing system
def count_writing_systems():
    rows = []
    for name in list(TIKTOKEN_MODELS) + list(HF_MODELS):
        tokens = read_vocabulary(name)

        counts = {}
        #for each token i get the writing system and i add it to the counts
        for token in tokens:
            system = writing_system(token)
            if system in counts:
                counts[system] = counts[system] + 1
            else:
                counts[system]= 1

        for system in counts:
            #how much of the vocab belongs to a writing system
            share = counts[system] / len(tokens)
            rows.append([name, system, counts[system], share])
    return pd.DataFrame(rows, columns=["tokenizer", "writing_system", "vocabulary_tokens", "share"])


# adds the writing system of every language as a column to the table of web presence
#, from the script in its code
def add_writing_systems(web_presence_table):
    df = web_presence_table.copy()
    systems=[]
    for script in df["script"]:
        #for each script append its writing systems name
        systems.append(SCRIPTS[script])
    df["writing_system"]= systems
    return df


# makes one table with a row per tokenizer and writing system with data from 2 tables
# from the web presence table: how many languages use itand their median token ratio and wikipedia articles
# from the vocabulary table:how many tokens the writing system has in the vocabulary
def summarise_writing_systems(web_presence_table, vocabulary_table):
    rows = []
    #for each tokenizer from the tokenizer column
    for tokenizer in web_presence_table["tokenizer"].unique():
        #keeps only the rows of the tokenizer that the loop is at
        tokenizer_languages = web_presence_table[web_presence_table["tokenizer"] == tokenizer]

        tokenizer_vocabulary = vocabulary_table[vocabulary_table["tokenizer"]==tokenizer]

        #for each writing system from the system colmn in web presence table
        for system in web_presence_table["writing_system"].unique():
            #keep only the rows with the writing system where the loop is at

            #keep the rows pf the tokenizers languages that use this writing system
            languages = tokenizer_languages[tokenizer_languages["writing_system"] == system]

            vocabulary_row = tokenizer_vocabulary[tokenizer_vocabulary["writing_system"] == system]

            # a writing system that is not in the vocabulary has 0 tokens
            tokens = 0
            if len(vocabulary_row) >0:
                #how many tokens does the writing system have at this specific tokenizer
                tokens = vocabulary_row["vocabulary_tokens"].iloc[0]

            #computes median ratio of the token ratio of the languages of this tokenizer and this writing system
            median_token_ratio = languages["token_ratio"].median()

            #sum of all articles from the languages with this tokenizer and writing system
            articles = languages["articles"].sum()
            rows.append([tokenizer, system, len(languages), median_token_ratio, articles, tokens])
    return pd.DataFrame(rows, columns=["tokenizer", "writing_system", "languages", "token_ratio",
                                       "articles", "vocabulary_tokens"])


# for each tokenizer it calculates 2 correlations between its 26 writing systems:
# wikipedia articles vs vocabulary tokens and vocabulary tokens vs token ratio
#
# the output is a table with one row per tokenizer
def correlate(writing_systems_table):
    rows = []
    for tokenizer in writing_systems_table["tokenizer"].unique():
        #take the rows of that tokenizer
        part = writing_systems_table[writing_systems_table["tokenizer"] == tokenizer]

        # corr gives a small table with the correlation of every pair of columns
        matrix = part[["articles", "vocabulary_tokens", "token_ratio"]].corr(method="spearman")
        #this outputs tables of the form:
                             #  articles  vocabulary_tokens  token_ratio
        #articles               1.00               0.82        -0.73
        #vocabulary_tokens      0.82               1.00        -0.87
        #token_ratio           -0.73              -0.87         1.00



        # do writing systems with more wikipedia articles have more tokens in the vocabulary
        wikipedia_vs_vocabulary = matrix["articles"]["vocabulary_tokens"]
        # do writing systems with more tokens in the vocabulary need fewer tokens for the same text
        vocabulary_vs_ratio = matrix["vocabulary_tokens"]["token_ratio"]
        rows.append([tokenizer, len(part), wikipedia_vs_vocabulary, vocabulary_vs_ratio])
    return pd.DataFrame(rows, columns=["tokenizer", "writing_systems", "wikipedia_vs_vocabulary",
                                       "vocabulary_vs_ratio"])


# stacked bar chart of how every vocabulary is divided between the writing systems
def plot_vocabulary_share(vocabulary_table):
    df = vocabulary_table.copy()

    # the small writing systems are put together as other
    groups = []
    for system in df["writing_system"]:
        if system in MAIN_SYSTEMS or system == "NO LETTERS":
            groups.append(system)
        else:
            groups.append("other")
    df["group"] = groups


    # one row per tokenizer and one column per group, sort=False keeps the tokenizers in their order
    #when several rows land in the same cell, their shares are added up
    #table will look like group       NO LETTERS  LATIN  other  CYRILLIC  ARABIC  DEVANAGARI    CJK
                         #GPT-4            0.081  0.896  0.006     0.007   0.001       0.000  0.009
    shares = df.pivot_table(index="tokenizer", columns="group", values="share",
                            aggfunc="sum", sort=False)
    #keeps the columns in the specific order
    shares = shares[MAIN_SYSTEMS + ["other", "NO LETTERS"]]

    #so that the shares become percentages
    shares = shares * 100

    shares.plot(kind="bar", stacked=True, rot=0,
                title="How each vocabulary is divided between writing systems",
                xlabel="", ylabel="% of the tokens in the vocabulary")
    # the legend goes next to the chart so it does not cover the bars
    plt.legend(bbox_to_anchor=(1, 1))
    plt.savefig("results/vocabulary_share.png", bbox_inches="tight")


# horizontal bar chart of the median token ratio of every writing system for one tokenizer
# the writing systems go from most vocabulary tokens at the top to fewest at the bottom the number is in the label
def plot_writing_systems(writing_systems_table, model):

    #take only the rows of the input model
    df = writing_systems_table[writing_systems_table["tokenizer"] == model]

    # barh draws the first row at the bottom so the fewest tokens go first

    #sort the rows by tokens in each writing system
    df = df.sort_values("vocabulary_tokens", ascending=True)

    #create labels
    systems = list(df["writing_system"])
    tokens = list(df["vocabulary_tokens"])
    labels = []
    for i in range(len(systems)):
        labels.append(f"{systems[i]} ({tokens[i]})")
    df["label"] = labels

    # figsize makes the chart taller so the 26 names fit under each other
    df.plot(kind="barh", x="label", y="token_ratio", legend=False, figsize=(6.4, 8),
            title=f"Token ratio of each writing system ({model})")
    plt.xlabel("median tokens compared to English")
    plt.ylabel("writing system (tokens in the vocabulary)")
    name = model.replace(" ", "_")
    plt.savefig(f"results/writing_systems_{name}.png", bbox_inches="tight")


if __name__ == "__main__":

    vocabulary_table = count_writing_systems()
    sanity_check(vocabulary_table)

    web_presence_table = pd.read_csv("results/web_presence.csv")

    web_presence_table = add_writing_systems(web_presence_table)
    writing_systems_table = summarise_writing_systems(web_presence_table, vocabulary_table)
    sanity_check(writing_systems_table)



    correlation = correlate(writing_systems_table)
    print(correlation)

    vocabulary_table.to_csv("results/vocabulary.csv", index=False)
    writing_systems_table.to_csv("results/writing_systems.csv", index=False)
    correlation.to_csv("results/vocabulary_correlation.csv", index=False)
    plot_vocabulary_share(vocabulary_table)
    #for each model plot their writing system distrobution /token ratio
    for model in writing_systems_table["tokenizer"].unique():
        plot_writing_systems(writing_systems_table, model)
