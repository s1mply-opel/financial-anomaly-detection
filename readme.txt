Files included in the folder:
- src/dataset_get.ipynb: contains the code to scrape Taiwan Stock Exchange website. 
- src/aggregate.ipynb: contains the code to combine the individual data scraped into a single dataset
- src/fraud_simulation.ipynb: contains the code to convert the normal dataset into a modified (fraud injected) dataset.
- models/lstm.ipynb: contains the code that instantiate LSTM model and train it on the modifiied dataset.
- models/randomforest.py : contains the code that instantiate the Random Forest model and run it on the modified dataset.
- models/xgboost.py: contains the code that instantiate the XGBoosts model and run it on the modified dataset.
- data/fraud_dataset.csv: the dataset used for LSTM.
- data/fraud_dataset_1.csv: the dataset used for Random Forest & XGBoost
- data/companies_number: contains the list of curated companies code, used by 'dataset_get.ipynb' to get the selected companies financial information.

To run the models:
*Ensure that the files are not moved from the original folders for smooth running experience, if not you have to change the file directory path manually.
	1. LSTM:
		- Open the notebook, and click 'Run All'  
		- At the end of the notebook, lies the stats of the model's performance
	2. Random Forest:
		- In a terminal, type 'python ./models/randomforest_model.py'
	3. XGBoost:
		- In a terminal, type 'python ./models/xgboost_model.py'

Note:
'fraud_dataset' and 'fraud_dataset_1' is slightly different due to how we decide to preprocess and clean the dataset for each model. but overall, the contents remains mostly the same.

