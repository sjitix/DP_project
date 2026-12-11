import os

import matplotlib.pyplot as plt
import pandas as pd
import requests
from bs4 import BeautifulSoup

from token_counts import sanity_check

WIKIPEDIAS_URL = "https://meta.wikimedia.org/wiki/List_of_Wikipedias"
CODES_URL = "https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3.tab"
MACRO_URL = "https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3-macrolanguages.tab"
# wikimedia asks every program to say who it is with a user agent (crazypolicy)
# without one the wikimedia and sil websites refuse the download
HEADERS = {"User-Agent": "DataProcessing/1.0"}


# downloads a file the first time, after that it is already in the data folder
def download(url, path):
    #if the file already exists do nothin
    if os.path.exists(path):
        return


    response= requests.get(url, headers=HEADERS)


    with open(path, "wb") as f:
        f.write(response.content)


# scrapes the list of wikipedias once and saves it
def read_wikipedias():
    #use the saved copy if there is one
    if os.path.exists("data/wikipedias.csv"):
        return pd.read_csv("data/wikipedias.csv")

    #grabbing list of wikipedia page
    response = requests.get(WIKIPEDIAS_URL, headers=HEADERS)

    #creates beautifulsoup object with the html of list of wikipedia page
    soup = BeautifulSoup(response.text, "html.parser")

    html_table = soup.find("table", class_="list-of-wikipedias-table")

    rows = []
    # the first row of the table is the header so it is skipped
    #the loop goes trough the wikipedia table row by row
    for tr in html_table.find_all("tr")[1:]:
        cells = []
        #for each row create a list with the contents of the cells
        for td in tr.find_all("td"):
            cells.append(td.text.strip())

        #eliminate the commas in the number from article
        articles =int(cells[4].replace(",", ""))

        #a row in my new data frame contains the language, its code,and the number of articles
        rows.append([cells[1], cells[3], articles])

    wikipedias_table = pd.DataFrame(rows, columns=["wiki_language", "wiki_code", "articles"])
    wikipedias_table.to_csv("data/wikipedias.csv", index=False)
    return wikipedias_table


# finds the wikipedia code  of one language
# inputs
#   three_letter_code: one flores language code (like arb for standard arabic)
#   two_letter_codes: dictionary  3 letter code->2 letter code
#                     ex {ron: ro, ara: ar,
#   macrolanguages: dictionary made from macrolanguage table, language->its group
#                   (ex {arb: ara, pes: fas, ...
#   wiki_codes: list with the codes of all wikipedias ex en
# output: the code of its wikipedia
def match_wiki(three_letter_code, two_letter_codes, macrolanguages, wiki_codes):

    #selects the macrolanguage code for the languages that are in a group
    macrolanguage_code = macrolanguages.get(three_letter_code, "")

    codes_to_try = [

        #we try om the two letter dictionary to see if it has 2 letter code
        two_letter_codes.get(three_letter_code, ""),

        #the code itself
        three_letter_code,

        #we try to see if the macrolanguage code has a two letter code
        two_letter_codes.get(macrolanguage_code, ""),

        #its macrolanguage code
        macrolanguage_code,
    ]
    for code in codes_to_try:
        #we return which code exists in wiki as well
        if code in wiki_codes:
            return code
    return ""


#matches the codes from the two tables and merges the two tables based on the codes
#also adds alphabet column
def add_web_presence(token_ratio_table, wikipedias_table):
    #get the codes files
    download(CODES_URL, "data/iso-639-3.tab")
    download(MACRO_URL, "data/iso-639-3-macrolanguages.tab")
    codes_table = pd.read_csv("data/iso-639-3.tab", sep="\t")
    macro_table = pd.read_csv("data/iso-639-3-macrolanguages.tab", sep="\t")

    # the 2 letter code of every 3 letter code
    two_letter_codes = {}
    for i in range(len(codes_table)):
        two_letter_codes[codes_table["Id"][i]] = codes_table["Part1"][i]

    # the macrolanguage of every language that is part of one
    macrolanguages = {}
    for i in range(len(macro_table)):
        macrolanguages[macro_table["I_Id"][i]] = macro_table["M_Id"][i]


    wiki_codes = list(wikipedias_table["wiki_code"])

    languages_table = token_ratio_table.copy()

    #add extra column to keep count of what languages are use latin alphabet
    alphabets = []
    for script in languages_table["script"]:
        if script == "Latn":
            alphabets.append("Latin")
        else:
            alphabets.append("other")
    languages_table["alphabet"] = alphabets

    matches = []
    #match the codes
    for three_letter_code in languages_table["language"]:
        wiki_code = match_wiki(three_letter_code, two_letter_codes, macrolanguages, wiki_codes)
        matches.append(wiki_code)
    languages_table["wiki_code"] = matches

    return pd.merge(languages_table, wikipedias_table, on="wiki_code", how="left")
# the merge outputs a table like this
#     code language script tokenizer  tokens  token_ratio alphabet wiki_code wiki_language  articles
# arb_Arab      arb   Arab     GPT-4   82288     3.027297    other        ar        Arabic 1341488.0
# eng_Latn      eng   Latn     GPT-4   27182     1.000000    Latin        en       English 7273420.0

#  correlation between wikipedia size and token ratio for each tokenizer
def correlate(web_presence_table, group):
    rows = []
    for tokenizer in web_presence_table["tokenizer"].unique():

        #take only the rows of that tokenizer the loop is at
        tokenizer_languages = web_presence_table[web_presence_table["tokenizer"] == tokenizer]

        # corr gives a small table with the correlation of every pair of columns
        matrix = tokenizer_languages[["articles", "token_ratio"]].corr(method="spearman")

        #computes correlation between wikipedia size and token ratio and does this for each tokenizer
        wikipedia_vs_ratio = matrix["articles"]["token_ratio"]
        rows.append([tokenizer, group, len(tokenizer_languages), wikipedia_vs_ratio])
    return pd.DataFrame(rows, columns=["tokenizer", "group", "languages", "wikipedia_vs_ratio"])


# scatter plot of token ratio vs wikipedia size for one tokenizer
#shows latin and other scripts in 2 colours
def plot_ratio_vs_wikipedia(web_presence_table, model):
    #keep only the rows of that model
    tokenizer_languages= web_presence_table[web_presence_table["tokenizer"] == model]

    #select rows of latin
    latin = tokenizer_languages[tokenizer_languages["alphabet"]== "Latin"]

    #sekect rows of others
    other = tokenizer_languages[tokenizer_languages["alphabet"]== "other"]

    plt.scatter(latin["articles"], latin["token_ratio"], label="Latin script")
    plt.scatter(other["articles"], other["token_ratio"], label="other scripts")
    plt.xscale("log")
    plt.title(f"token ratio and Wikipedia size({model})")
    plt.xlabel("Wikipedia articles")
    plt.ylabel("tokens compared to English")
    plt.legend()

    name = model.replace(" ", "_")
    plt.savefig(f"results/ratio_vs_wikipedia_{name}.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    token_ratio_table = pd.read_csv("results/token_ratio.csv")
    wikipedias_table = read_wikipedias()
    web_presence_table = add_web_presence(token_ratio_table, wikipedias_table)


    web_presence_table = web_presence_table.dropna(subset=["articles"])
    web_presence_table = web_presence_table.reset_index(drop=True)
    sanity_check(web_presence_table)

    # correlation for all languages, only latin and only other scripts
    latin_languages = web_presence_table[web_presence_table["alphabet"] == "Latin"]
    other_languages = web_presence_table[web_presence_table["alphabet"] == "other"]

    all_correlation = correlate(web_presence_table, "all")
    latin_correlation = correlate(latin_languages, "Latin")
    other_correlation = correlate(other_languages, "other")
    correlation = pd.concat([all_correlation, latin_correlation, other_correlation],
                            ignore_index=True)
    print(correlation)

    web_presence_table.to_csv("results/web_presence.csv", index=False)
    correlation.to_csv("results/correlation.csv", index=False)
    # one chart per tokenizer, plt.close in the function makes every chart start empty
    for model in web_presence_table["tokenizer"].unique():
        plot_ratio_vs_wikipedia(web_presence_table, model)
