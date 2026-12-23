![Illustration: a surface learned by boosted trees](assets/banner.jpg)

# Purchase prediction

**1st place, DSBA Kaggle competition, CentraleSupélec × ESSEC, 2025.**
Team Meowchine Learning: Mizaan-Abbas Katchera, Nawfel Bouazza, Jean Truding, Timothée Pommier

[Report (PDF)](report/report.pdf) · [Code](purchase_prediction.py)

Will an e-commerce session end in a purchase? The score is the F1 on the purchase class.

| | F1 |
|---|---|
| Public leaderboard | 0.79855 |
| Private leaderboard | 0.78466 |

## Approach

* **Features.** 227 features built from 15 columns: campaign phases, cart size, prices and discounts, engagement and their interactions.
* **Validation.** Split by time (train on days 1 to 50, validate on days 51 to 100), so the score reflects predictions on future sessions.
* **Models.** A weighted average of CatBoost (70%), HistGradientBoosting (27%), Extra Trees (2%), XGBoost (0.5%) and LightGBM (0.5%).
* **Stability.** Every model is trained with 25 random seeds and the predictions are averaged.

Campaign and time features helped most: +0.035 F1 in our ablation.

![Validation F1 rises from 0.721 to 0.802 as features are added](assets/kaggle.png)

## Limits

* The categorical averages (target encoding) are computed on the training data itself, which can leak some information into the validation score.
* We made 115 submissions, so the public score is slightly optimistic. The private score is 0.014 lower.

## Run it

```bash
pip install -r requirements.txt
python purchase_prediction.py
```

Place `train_dataset_M1_with_id.csv` and `test_dataset_M1_with_id.csv` next to the script. The competition data is not included. A full run takes about one hour.
