# The token tax

## How to run

1. Make sure to have Python 3.14 or newer.
2. Open a terminal in this folder (the folder with token_counts.py(dp_project).
3. Install the packages:

   pip install -r requirements.txt

4. Run the three scripts in this order:

   python token_counts.py
   python web_presence.py
   python vocabulary.py

5. Resulting charts appear in the results folder. You can also  open index.html in your browser to see the results.

## Good to know:

- The first run needs to download FLORES data set  , the tokenizer files and the language code tables and the download fails without internet connection.
- The py files take a few minutes to go trough all data and generate results
- The warning "PyTorch was not found" doesn’t create problems because I don’t use pytorch
- Always run the scripts from this folder, because they read from data/ and save to results/.

