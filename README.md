# 🎧 Spotify Track Popularity Classification

![Cover](cover.png)

A full machine learning pipeline to classify whether a Spotify track is **popular** or **not**, based on audio features and playlist metadata.  
The notebook walks through data cleaning, feature engineering (including extracting `release_year`), and trains multiple models with evaluation and final selection.

---

## 📁 Project Structure

```

spotify_popularity_classification/
├── data/
│   ├── high_popularity_spotify_data.csv
│   └── low_popularity_spotify_data.csv
├── spotify_popularity_classification.ipynb  # Main notebook
├── requirements.txt                         # Python dependencies
└── README.md

````

---

## ⚙️ Setup Instructions

1. **Create** a Python 3.10+ environment  
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook**:

   ```bash
   jupyter notebook
   ```

---

## 📈 Model Selection and Evaluation

| Model                           | Feature Set                               | Key Metrics (Test)                                       | Notes                                                    |
| ------------------------------- | ----------------------------------------- | -------------------------------------------------------- | -------------------------------------------------------- |
| **Decision Tree**               | Numeric + one-hot genres/subgenres        | Accuracy 0.765; macro F1 0.71                            | Interpretable baseline; underperforms RF/LR.             |
| **Random Forest**               | Numeric (full)                            | Accuracy 0.774; macro F1 0.735; OOB 0.761                | Captures nonlinearities; more complex; importances vary. |
| **KNN**                         | Scaled numeric only                       | Accuracy 0.752; macro F1 ~0.71                           | Sensitive to k and scaling; not selected.                |
| **Logistic Regression (tuned)** | Numeric + genres/subgenres + release_year | **Accuracy 0.880**; **ROC AUC 0.946**; **macro F1 0.87** | ✅ Final pick: best metrics + coefficient transparency.   |

---

### 📌 Key Takeaways

* Evaluated multiple classifiers using accuracy, macro F1, and ROC AUC (when applicable)
* Decision Tree served as a simple, interpretable baseline
* Random Forest captured nonlinear relationships and outperformed the tree, but adds complexity
* KNN was sensitive to scaling and k-value; underperformed others
* **Tuned Logistic Regression** performed best overall and offered clear model coefficients

> 🔥 **Final choice**: **Logistic Regression (tuned)** — for best balance of performance, simplicity, and explainability
> 🪄 **Alternative**: Random Forest if prioritizing nonlinear learning over model transparency

---

## 🧠 Features Used

* Audio features: `energy`, `tempo`, `danceability`, `valence`, etc.
* Categorical: `playlist_genre`, `playlist_subgenre`
* Engineered: `release_year` (from album metadata)
