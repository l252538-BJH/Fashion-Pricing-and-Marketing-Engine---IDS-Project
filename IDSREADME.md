# Fashion-Pricing-and-Marketing-Engine---IDS-Project
This repository is built for Intro to Data Science Semester Project

##PHASE 1 : OBTAINING THE DATA SET

##PART 1: FINDING OUT WHICH WEBSITES ALLOW WEBSCRAPPING

The initial step of the project is to do web scrapping in order to obtain a dataset. In order, to identify which websites allow web scrapping the starting step of the project is to run a small python code and input links of several websites in it. The results of the code are saved as an csv file which is named as <a href = "https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/scrapability_report3.csv">FinalScrappabilityReport</a>


<a href="https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/Screenshot%202026-11-18%20222710.png">ScrappedReviewImage</a>
<img width="959" height="390" alt="Screenshot 2026-11-18 222710" src="https://github.com/user-attachments/assets/0f449507-2dd9-45ff-8b5b-1a0b982ab3b6" />

----------------------------------------------------------------------------------
NEW UPDATES ARE HERE 
🧵 Fair Price Estimator for Unstitched Pakistani Eastern Wear

Advanced Fabric Estimation, Multi-Brand Price Comparison & Market-Entry Pricing Suite

A Project by ABM

📌 Project Overview

The Fair Price Estimator for Unstitched Pakistani Eastern Wear is an end-to-end data science and machine learning application tailored for the Pakistani retail fashion industry. It empowers shoppers to compare fair market prices across leading Pakistani clothing brands and helps emerging fashion entrepreneurs benchmark their manufacturing costs against established market tiers.

Key Capabilities:

1. Multi-Brand Competitive Comparison: Side-by-side price estimation across 6 major Pakistani brands (Alkaram Studio, Limelight, Ideas by Gul Ahmed, Asim Jofa, Nishat Linen, and Maria B) for identical garment specifications.

2. Fabric Requirement & Waste Calculator: Calculates exact fabric meterage required based on gender, piece configuration (1-piece, 2-piece, 3-piece), and silhouette components, highlighting leftover fabric or shortages.

3. Business & Market-Entry Strategy: Generates Budget, Mid-Tier, and Premium retail pricing bands for new brands alongside profit margin calculations.

4. Silhouette Classification & Collection Clustering: ML-driven classification and segmentation of garment designs.

5. Live Market Price Validation: Benchmarks raw regression model outputs against real-time retail catalog snapshots.


🔗 Quick Links & Resources: 

🌐 Live Deployed Website (Streamlit Cloud): <a href = "https://fashion-pricing-and-marketing-engine---ids-project-3h47miixjvk.streamlit.app/">Fashion-Pricing-Engine</a>

📊 Raw Dataset: <a href = "https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/raw_dataset%20(1).csv">Raw Dataset</a>

📊 Preprocessed Dataset:  <a href = "https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/fp.csv">Preprocessed-Visualisations</a>

 <a href = "[https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/fp.csv](https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/fp_ml_encoded.csv)">Preprocessed-Machine-Learning</a>



📓 Data Scraping :  <a href = "[https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/fp.csv](https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/fp_ml_encoded.csv)">Preprocessed-Machine-Learning</a>


📓 Preprocessing Notebooks: <a href = "https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/FP(FINAL).ipynb">Final-Preprocessing-Notebook</a>


🧠 Model Training Notebooks: <a href = "[[https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/fp.csv](https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/fp_ml_encoded.csv)](https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/deployment(updated%20verison).ipynb)">Model-Deployment</a>

Final File: <a href = "[[[https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/fp.csv](https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/fp_ml_encoded.csv)](https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/deployment(updated%20verison).ipynb)](https://github.com/l252538-BJH/Fashion-Pricing-and-Marketing-Engine---IDS-Project/blob/main/finalApp.py)">Final-App</a>


🏗️ End-to-End Project Pipeline

[1. Web Scraping] ──▶ [2. Data Cleaning & Feature Engineering] ──▶ [3. ML Training] ──▶ [4. .pkl]


1. Web Scraping & Data Collection

Target Sources: Official e-commerce storefronts of leading Pakistani unstitched fashion houses (Alkaram Studio, Asim Jofa, Ideas by Gul Ahmed, Limelight, Nishat Linen, Maria B).

Extracted Attributes: Product titles, retail prices (PKR), fabric compositions, seasonal collections, garment piece counts, component lengths (shirt, trouser, dupatta in meters), and embellishment metadata.

Scraper Code: 

2. Data Preprocessing & Feature Engineering

Raw scraped catalog text was cleaned, standardized, and transformed into structured features:

Fabric Grouping (fabric_type_grp): Normalized diverse textile names into 16 standardized categories (Lawn, Jacquard, Cambric, Khaddar, Karandi, Silk, Viscose, Organza, Cotton, Chiffon, Velvet, Net, Linen, Blended, Wash & Wear, Other).

Length Standardization: Extracted and imputed component lengths (shirt_length_m, trouser_length_m, dupatta_length_m) using brand-specific dataset benchmarks.

Craftsmanship & Tier Flags: Engineered binary indicators (is_printed, is_dyed, has_embroidery, name_luxury) and encoded categorical dimensions (brand_name, season_clean, gender_encoded, pieces_known).

Target Transformation: Applied logarithmic scaling (log(price)) to stabilize variance across everyday lawn suits and luxury velvet/bridal ensembles.

Preprocessing Notebook: Available in INSERT_PREPROCESSING_FILENAME_HERE.

3. Machine Learning Models & .pkl Artifacts

Three specialized models were trained, evaluated, and serialized using joblib inside the models/ directory:



4. Interactive Web Application (app.py)

Built with Streamlit and custom CSS (Playfair Display & Nunito typography with a warm, editorial eastern-wear palette), the web app features six interactive modules:

Multi-Brand Price Comparison

Business / Market Entry Pricing

Silhouette Classification

Collection Clustering

Model Performance & Overview

Market Price Validation


├── models/
│   ├── classification_model.pkl   # Serialized silhouette classifier
│   ├── clustering_model.pkl       # Serialized collection clustering model
│   ├── regression_model.pkl       # Serialized price estimation model
│   └── metadata.pkl               # Model evaluation metrics & metadata
├── notebooks/                     # (Optional) Scraping & EDA notebooks
│   └── INSERT_NOTEBOOK_NAME.ipynb
├── app.py                         # Main Streamlit web application
├── requirements.txt               # Python dependencies for deployment
└── README.md                      # Project documentation




Create and activate a virtual environment (recommended):
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

Install dependencies:
pip install -r requirements.txt

Ensure .pkl models are in place:
Verify that classification_model.pkl, clustering_model.pkl, regression_model.pkl, and metadata.pkl exist inside the models/ folder.

Run the Streamlit app:
streamlit run finalApp.py

☁️ Deployment on Streamlit Community Cloud

This repository is configured for direct deployment on Streamlit Community Cloud:
Push your active branch (containing app.py, requirements.txt, and models/) to GitHub.

Sign in to Streamlit Community Cloud and click Create app.
Select this repository, choose your target branch, and set the Main file path to app.py.
Click Deploy to launch the live web interface.

👥 Authors & Acknowledgments

Developed by: 
Ali Mumtaz
Bakhtia Hassan 
Momna Amir 








