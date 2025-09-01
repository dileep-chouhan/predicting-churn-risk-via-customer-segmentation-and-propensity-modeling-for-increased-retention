# Predicting Churn Risk via Customer Segmentation and Propensity Modeling for Increased Retention

**Overview:**

This project focuses on predicting customer churn risk for a retail business using customer segmentation and propensity modeling.  The analysis leverages customer transaction data to identify distinct segments with varying churn probabilities. This allows for the development of targeted retention strategies aimed at maximizing customer lifetime value by focusing efforts on high-risk segments.  The project employs unsupervised learning for segmentation and supervised learning for propensity modeling.

**Technologies Used:**

* Python 3
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn


**How to Run:**

1. **Install Dependencies:**  Ensure you have Python 3 installed. Then, navigate to the project directory in your terminal and install the required Python libraries using pip:

   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Script:** Execute the main script using:

   ```bash
   python main.py
   ```

**Example Output:**

The script will print key findings of the analysis to the console, including:

* Summary statistics of customer segments.
* Churn probabilities for each segment.
* Evaluation metrics for the propensity model (e.g., precision, recall, F1-score, AUC).

Additionally, the script will generate several visualizations saved as PNG files in the `output` directory, including:

* Charts illustrating customer segment characteristics.
* Plots depicting the performance of the propensity model.


**Project Structure:**

```
Predicting Churn Risk/
├── data/             # Raw data and processed data files
│   └── ...
├── src/              # Source code
│   └── main.py       # Main script
│   └── ...          # Other modules
├── output/           # Output files (plots, etc.)
│   └── ...
├── requirements.txt  # Project dependencies
└── README.md         # This file
```

**Contributing:**

Contributions are welcome! Please open an issue or submit a pull request.


**License:**

[Specify your license here, e.g., MIT License]