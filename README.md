# SNIa or SNIax... what does photometry say? [AST424-Project]
SNIax Classification using Simulated Lightcurve Data from the PLAsTiCC Dataset.  
AST424H1, Oct. 2026 - Dec. 2026, Adam Cruz, Luna Sarrazin, Yibo Zhang. 
No AI was used in the drafting of this document.

## How-to

### 0. About this project

This project looks at simulated SNIa and SNIax lightcurve data from the PLAsTiCC dataset, and whether features we identify in these lightcurves can be used to classify the two types of supernovae separately. Features are analyzed separately, and combined into a machine learning classifier using a Sci-Kit Learn implementation, resulting in above 80% and 66% classification success for SNIa and SNIax respectively on even training dataset sizes. 

This README focuses on getting the code running. Check [the ABOUT](ABOUT.md) for more details on what this project is all about!

### 1. Installing dependencies

Here's a (slightly long) `pip` prompt to get every library you need. We require that specific version of `numpy` for compatibility reasons with `lsdb`.

```
pip install -q lsdb huggingface_hub numpy==2.0.0 scipy pandas matplotlib nested-pandas statsmodels scikit-learn astropy sncosmo 
```

### 2. Getting data
All data is retrieved from the MultiModal Universe copy of the PLAsTiCC data on [HuggingFace](https://huggingface.co/datasets/UniverseTBD/mmu_plasticc). This is done using the lsdb package. Only the smaller, 1000 and 2000 sample size files, are included in the repository. Other sizes are not included in the repo because of the HUGE size of the dataset. To obtain any other sample sizes, the database is queried and the returned data saved to two Pickle (`.pkl`) files, one for SNIa data and the other for SNIax data. These `.pkl` files are used in all our scripts.

#### Option 1: Save individual sample sizes

The `data/data_ops.py` script saves a sub-sample of the PLAsTiCC dataset to disk as `.pkl` files. The script takes a while to run (15mins on a decently beefy plugged in laptop on a good day) and requires a _bunch_ of available disk space. **Make sure you have at least ~10GB available disk space before running the script.** Querying the PLAsTiCC database (done when the script runs) requires that amount of free disk space.

When running the script, you will be prompted for the size of the sample to take and the seed for random sampling. The sample size is the number of objects you want to save for SNIa and SNIax individually: setting it to 1000 will return two files with 1000 SNIa and 1000 SNIax respectively.

The data files are saved in the `data` directory, and you're all set!

#### Option 2: Save multiple sample sizes

Alternatively, you can use `data/data_spl.py`. Its function is the same as `data_ops`, except it allows for generating multiple files of different sample sizes. The sample sizes to save are set in the `SPL_SIZES` global array after the imports at the top of the script. This script has similar disk requirements to `data_ops`.

The data files are saved in the `data` directory, and you're all set!

### 3. Running the scripts

The `processing` directory contains all the Python scripts for machine learning classification (`ml.py`) feature analysis (others). `filters.py` is a constants file used in other scripts for easier access to common values. `clean_lc.py` is a helper script for `salt2_chi2.py` and `rise_time.py` that performs lightcurve data pruning.

#### Option 1: Running individual feature scripts

Filter scripts can be run as standalone scripts. To do so, the only change to do is to set the path and filename to your `.pkl` files in the `open` statements used in the `__main__` block.

#### Option 2: Machine learning script run

The machine learning classifier can be run with the `ml.py` script. The script runs the feature analysis scripts, trains the model on a fraction of the data, and classifies the remainder. The script then outputs a confusion matrix, as well as a log of the results as a text file, both in the `output/ml` directory by default. 

The script parameters determining the settings for the classifier (such as the number of classifier test runs, the training data fraction, the location of output files and their names...) are set as global variables at the top of the file, after the imports. These can be changed to perform custom tests. See the script and its docstring for more information on how to run it with custom settings.
