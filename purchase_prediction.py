"""
KAGGLE CHALLENGE - PURCHASE PREDICTION
Team Meowchine Learning
M1 DSBA - Foundations of Machine Learning

This is our final submission (v7.9) that got us 0.79855 on public LB.
We tried a lot of different approaches before landing on this one.

The main idea is to use 5 different models and average their predictions
to get more stable results. We also use multiple random seeds to reduce
variance (we noticed our scores were jumping around a lot with single seeds).
"""

import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import warnings
import gc
import os

warnings.filterwarnings('ignore')

# We use 25 different seeds and average everything
# This was kind of overkill but it helped stabilize our score
SEEDS = [1, 2, 5, 7, 11, 13, 19, 23, 29, 37,
         42, 53, 64, 77, 89, 97, 101, 123, 256, 512,
         777, 888, 999, 1234, 2024]
N_SEEDS = len(SEEDS)

print("=" * 70)
print("KAGGLE v7.9 - Team Meowchine Learning")
print(f"Using {N_SEEDS} seeds, 5 models, quadruple batch averaging")
print("=" * 70)

# =============================================================================
# DATA LOADING
# Change these paths to match where your files are
# =============================================================================
DATA_DIR = "."  # current directory, change if needed

train_path = os.path.join(DATA_DIR, "train_dataset_M1_with_id.csv")
test_path = os.path.join(DATA_DIR, "test_dataset_M1_with_id.csv")

print(f"\nLoading data from {DATA_DIR}...")
train = pd.read_csv(train_path)
test = pd.read_csv(test_path)
print(f"Train shape: {train.shape}, Test shape: {test.shape}")


# =============================================================================
# FEATURE ENGINEERING
# This function creates all our features. We ended up with 227 features
# which is probably too many but the tree models handle it fine.
# =============================================================================
def create_features(df, target_encodings=None, is_train=True):
    """
    Creates all the features we use. This got pretty messy over time
    as we kept adding stuff, but it works so we didn't clean it up.
    
    Main feature groups:
    - Temporal stuff (day of campaign, cyclical features)
    - Cart features (how many items, thresholds, etc)
    - Price/discount features
    - Engagement features
    - Interactions between features
    - Target encoding for categoricals
    """
    df = df.copy()
    ids = df['id'] if 'id' in df.columns else None
    target = df['Purchase'] if 'Purchase' in df.columns else None

    # Track which values were missing (might be informative)
    for col in ['Age', 'Price', 'Items_In_Cart', 'Reviews_Read', 'Payment_Method',
                'Referral_Source', 'Engagement_Score', 'Socioeconomic_Status_Score']:
        if col in df.columns:
            df[f'{col}_Missing'] = df[col].isna().astype(int)

    # Fill missing values
    # We tried different imputation methods but median worked best
    # KNN imputation overfit badly on this small dataset
    if 'Age' in df.columns:
        if 'Category' in df.columns and 'Device_Type' in df.columns:
            df['Age'] = df.groupby(['Category', 'Device_Type'])['Age'].transform(
                lambda x: x.fillna(x.median()))
        df['Age'] = df['Age'].fillna(df['Age'].median())

    if 'Price' in df.columns and 'Category' in df.columns:
        df['Price'] = df.groupby('Category')['Price'].transform(lambda x: x.fillna(x.median()))
        df['Price'] = df['Price'].fillna(df['Price'].median())

    if 'Campaign_Period' in df.columns:
        df['Campaign_Period'] = df['Campaign_Period'].fillna(
            df['Day'].apply(lambda x: (25 <= x <= 50) or (75 <= x <= 90)))

    df['Items_In_Cart'] = df['Items_In_Cart'].fillna(0) if 'Items_In_Cart' in df.columns else 0
    df['Reviews_Read'] = df['Reviews_Read'].fillna(0) if 'Reviews_Read' in df.columns else 0

    for col in ['Engagement_Score', 'Socioeconomic_Status_Score', 'Discount', 'Category', 'Gender', 'AB_Bucket']:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    for col in ['Time_of_Day', 'Device_Type', 'Payment_Method', 'Referral_Source']:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')

    # --- TEMPORAL FEATURES ---
    # The campaigns run on days 25-50 and 75-90
    # We thought behavior would differ based on where in the campaign we are
    df['Is_Campaign'] = df['Campaign_Period'].astype(int)
    df['Day_Normalized'] = df['Day'] / 100.0
    df['Day_Squared'] = df['Day_Normalized'] ** 2
    df['Day_Cubed'] = df['Day_Normalized'] ** 3
    df['Day_Quartic'] = df['Day_Normalized'] ** 4
    df['Day_Log'] = np.log1p(df['Day'])
    df['Day_Sqrt'] = np.sqrt(df['Day'])
    df['Day_Inv'] = 1 / (df['Day'] + 1)

    # Cyclical encoding for weekly patterns
    # We read about this in a blog post and it seemed to help a bit
    for period in [5, 7, 10, 14, 21, 30]:
        df[f'Day_Sin_{period}'] = np.sin(2 * np.pi * df['Day'] / period)
        df[f'Day_Cos_{period}'] = np.cos(2 * np.pi * df['Day'] / period)

    # Which campaign are we in (1st or 2nd)
    df['Campaign_Phase'] = 0
    df.loc[(df['Day'] >= 25) & (df['Day'] <= 50), 'Campaign_Phase'] = 1
    df.loc[(df['Day'] >= 75) & (df['Day'] <= 90), 'Campaign_Phase'] = 2

    # Day within the campaign (resets for each campaign)
    df['Campaign_Day'] = 0
    mask1 = (df['Day'] >= 25) & (df['Day'] <= 50)
    df.loc[mask1, 'Campaign_Day'] = df.loc[mask1, 'Day'] - 25
    mask2 = (df['Day'] >= 75) & (df['Day'] <= 90)
    df.loc[mask2, 'Campaign_Day'] = df.loc[mask2, 'Day'] - 75

    # Campaign phase indicators (start, middle, end, etc)
    # The idea is people might rush to buy at the end
    df['Campaign_Start'] = ((df['Campaign_Day'] >= 1) & (df['Campaign_Day'] <= 3)).astype(int)
    df['Campaign_Early'] = ((df['Campaign_Day'] >= 4) & (df['Campaign_Day'] <= 8)).astype(int)
    df['Campaign_Mid'] = ((df['Campaign_Day'] >= 9) & (df['Campaign_Day'] <= 17)).astype(int)
    df['Campaign_Late'] = ((df['Campaign_Day'] >= 18) & (df['Campaign_Day'] <= 22)).astype(int)
    df['Campaign_End'] = ((df['Campaign_Day'] >= 23) & (df['Campaign_Day'] <= 26)).astype(int)

    df['Pre_Campaign'] = ((df['Day'] >= 20) & (df['Day'] <= 24)).astype(int)
    df['Post_Campaign'] = ((df['Day'] >= 51) & (df['Day'] <= 74)).astype(int)
    df['Between_Campaigns'] = ((df['Day'] >= 51) & (df['Day'] <= 74)).astype(int)

    # --- CART FEATURES ---
    # Items_In_Cart turned out to be super important
    # Empty cart = very likely to buy, full cart = probably just browsing
    if 'Items_In_Cart' in df.columns:
        df['Has_Items'] = (df['Items_In_Cart'] > 0).astype(int)
        df['Empty_Cart'] = (df['Items_In_Cart'] == 0).astype(int)
        df['Single_Item'] = (df['Items_In_Cart'] == 1).astype(int)
        df['Two_Items'] = (df['Items_In_Cart'] == 2).astype(int)
        df['Few_Items'] = ((df['Items_In_Cart'] >= 1) & (df['Items_In_Cart'] <= 2)).astype(int)
        df['Many_Items'] = (df['Items_In_Cart'] >= 3).astype(int)
        df['Cart_Full'] = (df['Items_In_Cart'] >= 5).astype(int)
        df['Cart_Very_Full'] = (df['Items_In_Cart'] >= 7).astype(int)
        df['Cart_Ultra_Full'] = (df['Items_In_Cart'] >= 10).astype(int)
        df['Cart_Mega_Full'] = (df['Items_In_Cart'] >= 12).astype(int)
        
        # Polynomial transforms to capture non-linear effects
        df['Items_Squared'] = df['Items_In_Cart'] ** 2
        df['Items_Cubed'] = df['Items_In_Cart'] ** 3
        df['Items_Sqrt'] = np.sqrt(df['Items_In_Cart'])
        df['Items_Log'] = np.log1p(df['Items_In_Cart'])
        df['Items_Exp'] = np.exp(df['Items_In_Cart'] / 10.0)
        
        # Exact count indicators (maybe certain numbers are special?)
        for threshold in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
            df[f'Items_Above_{threshold}'] = (df['Items_In_Cart'] > threshold).astype(int)
            df[f'Items_Exactly_{threshold}'] = (df['Items_In_Cart'] == threshold).astype(int)

    # --- PRICE AND DISCOUNT FEATURES ---
    if 'Price' in df.columns and 'Discount' in df.columns:
        df['Effective_Price'] = df['Price'] * (1 - df['Discount'] / 100)
        df['Discount_Amount'] = df['Price'] * df['Discount'] / 100
        df['Has_Discount'] = (df['Discount'] > 0).astype(int)
        df['No_Discount'] = (df['Discount'] == 0).astype(int)
        
        # Psychological thresholds (20% off feels different than 19% off)
        for threshold in [10, 15, 20, 25, 30, 35, 40]:
            df[f'Discount_Above_{threshold}'] = (df['Discount'] > threshold).astype(int)
        
        df['Price_Normalized'] = df['Price'] / df['Price'].max()
        df['Price_Squared'] = df['Price'] ** 2
        df['Price_Log'] = np.log1p(df['Price'])
        df['Price_Sqrt'] = np.sqrt(df['Price'])
        df['Price_Inv'] = 1 / (df['Price'] + 1)
        
        # Price bins (budget, mid-range, premium, etc)
        price_bins = pd.cut(df['Price'], bins=[0, 100, 200, 300, 400, 500, 600, 700, 800, 10000], 
                           labels=[0,1,2,3,4,5,6,7,8])
        df['Price_Bin_Detailed'] = price_bins.cat.codes
        df.loc[df['Price_Bin_Detailed'] == -1, 'Price_Bin_Detailed'] = 4
        
        df['Discount_Ratio'] = df['Discount'] / 100
        df['Savings_Ratio'] = df['Discount_Amount'] / (df['Price'] + 1)
        df['Price_After_Discount_Ratio'] = df['Effective_Price'] / (df['Price'] + 1)
        
        # Cart value features
        if 'Items_In_Cart' in df.columns:
            df['Total_Cart_Value'] = df['Items_In_Cart'] * df['Effective_Price']
            df['Total_Cart_Value_Before'] = df['Items_In_Cart'] * df['Price']
            df['Total_Savings'] = df['Items_In_Cart'] * df['Discount_Amount']
            df['Avg_Item_Value'] = df['Total_Cart_Value'] / (df['Items_In_Cart'] + 1)
            df['Price_Per_Item'] = df['Effective_Price'] / (df['Items_In_Cart'] + 1)
            
            for q in [0.25, 0.5, 0.75, 0.9]:
                df[f'CartValue_Above_Q{int(q*100)}'] = (df['Total_Cart_Value'] > df['Total_Cart_Value'].quantile(q)).astype(int)
            
            df['High_Value_Cart'] = (df['Total_Cart_Value'] > df['Total_Cart_Value'].quantile(0.75)).astype(int)
            df['Very_High_Value'] = (df['Total_Cart_Value'] > df['Total_Cart_Value'].quantile(0.9)).astype(int)
            df['Low_Value_Cart'] = (df['Total_Cart_Value'] < df['Total_Cart_Value'].quantile(0.25)).astype(int)

    # --- ENGAGEMENT FEATURES ---
    if 'Engagement_Score' in df.columns:
        df['Eng_Normalized'] = df['Engagement_Score'] / df['Engagement_Score'].max()
        df['Eng_Squared'] = df['Engagement_Score'] ** 2
        df['Eng_Cubed'] = df['Engagement_Score'] ** 3
        df['Eng_Log'] = np.log1p(df['Engagement_Score'])
        df['Eng_Sqrt'] = np.sqrt(df['Engagement_Score'])
        
        # Quantile-based features
        for q in [0.1, 0.25, 0.33, 0.5, 0.66, 0.75, 0.9, 0.95]:
            df[f'Eng_Above_Q{int(q*100)}'] = (df['Engagement_Score'] > df['Engagement_Score'].quantile(q)).astype(int)
        
        df['High_Engagement'] = (df['Engagement_Score'] > df['Engagement_Score'].quantile(0.75)).astype(int)
        df['Very_High_Engagement'] = (df['Engagement_Score'] > df['Engagement_Score'].quantile(0.9)).astype(int)
        df['Ultra_High_Engagement'] = (df['Engagement_Score'] > df['Engagement_Score'].quantile(0.95)).astype(int)
        df['Low_Engagement'] = (df['Engagement_Score'] < df['Engagement_Score'].quantile(0.25)).astype(int)
        df['Very_Low_Engagement'] = (df['Engagement_Score'] < df['Engagement_Score'].quantile(0.1)).astype(int)

    # --- REVIEWS FEATURES ---
    # People who read reviews are doing research before buying
    if 'Reviews_Read' in df.columns:
        df['Read_Reviews'] = (df['Reviews_Read'] > 0).astype(int)
        df['Many_Reviews'] = (df['Reviews_Read'] >= 3).astype(int)
        df['Very_Many_Reviews'] = (df['Reviews_Read'] >= 5).astype(int)
        df['Ultra_Many_Reviews'] = (df['Reviews_Read'] >= 7).astype(int)
        df['Reviews_Squared'] = df['Reviews_Read'] ** 2
        df['Reviews_Log'] = np.log1p(df['Reviews_Read'])
        df['Reviews_Sqrt'] = np.sqrt(df['Reviews_Read'])

    # --- ENGAGEMENT x REVIEWS INTERACTIONS ---
    if 'Engagement_Score' in df.columns and 'Reviews_Read' in df.columns:
        df['Engagement_x_Reviews'] = df['Engagement_Score'] * df['Reviews_Read']
        df['Engagement_Per_Review'] = df['Engagement_Score'] / (df['Reviews_Read'] + 1)
        df['Reviews_Per_Engagement'] = df['Reviews_Read'] / (df['Engagement_Score'] + 1)
        df['High_Eng_Many_Reviews'] = df['High_Engagement'] * df['Many_Reviews']
        df['Very_High_Eng_Very_Many_Reviews'] = df['Very_High_Engagement'] * df['Very_Many_Reviews']

    # --- CATEGORICAL ENCODING ---
    time_map = {'morning': 0, 'afternoon': 1, 'afterno0n': 1, 'evening': 2, 'Unknown': 1}
    df['Time_Encoded'] = df['Time_of_Day'].map(time_map) if 'Time_of_Day' in df.columns else 1
    device_map = {'Mobile': 0, 'Desktop': 1, 'Tablet': 2, 'Unknown': 0}
    df['Device_Encoded'] = df['Device_Type'].map(device_map) if 'Device_Type' in df.columns else 0

    # Time of day indicators
    if 'Time_of_Day' in df.columns:
        df['Evening_Shopping'] = (df['Time_of_Day'] == 'evening').astype(int)
        df['Morning_Shopping'] = (df['Time_of_Day'] == 'morning').astype(int)
        df['Afternoon_Shopping'] = df['Time_of_Day'].isin(['afternoon', 'afterno0n']).astype(int)

    # Device type indicators
    if 'Device_Type' in df.columns:
        df['Mobile_User'] = (df['Device_Type'] == 'Mobile').astype(int)
        df['Desktop_User'] = (df['Device_Type'] == 'Desktop').astype(int)
        df['Tablet_User'] = (df['Device_Type'] == 'Tablet').astype(int)

    # --- DEVICE x TIME INTERACTIONS ---
    # Maybe mobile users behave differently in the evening?
    if 'Mobile_User' in df.columns and 'Evening_Shopping' in df.columns:
        df['Mobile_Evening'] = df['Mobile_User'] * df['Evening_Shopping']
        df['Mobile_Morning'] = df['Mobile_User'] * df['Morning_Shopping']
        df['Mobile_Afternoon'] = df['Mobile_User'] * df['Afternoon_Shopping']
        df['Desktop_Evening'] = df['Desktop_User'] * df['Evening_Shopping']
        df['Desktop_Morning'] = df['Desktop_User'] * df['Morning_Shopping']
        df['Desktop_Afternoon'] = df['Desktop_User'] * df['Afternoon_Shopping']
        df['Tablet_Evening'] = df['Tablet_User'] * df['Evening_Shopping']

    # --- EMAIL INTERACTION FEATURES ---
    if 'Email_Interaction' in df.columns:
        df['Email_x_Campaign'] = df['Email_Interaction'] * df['Is_Campaign']
        df['Email_x_Engagement'] = df['Email_Interaction'] * df['Engagement_Score']
        df['Email_x_Reviews'] = df['Email_Interaction'] * df['Reviews_Read']
        df['Email_x_Items'] = df['Email_Interaction'] * df['Items_In_Cart']
        df['Email_x_Price'] = df['Email_Interaction'] * df['Price']
        df['Email_x_Discount'] = df['Email_Interaction'] * df['Discount']
        df['Email_x_Mobile'] = df['Email_Interaction'] * df['Mobile_User']
        df['Email_x_Evening'] = df['Email_Interaction'] * df['Evening_Shopping']
        df['No_Email_High_Engagement'] = ((df['Email_Interaction'] == 0) & (df['Engagement_Score'] > 3)).astype(int)
        df['Email_High_Items'] = df['Email_Interaction'] * df['Many_Items']

    # --- CART INTERACTIONS ---
    if 'Items_In_Cart' in df.columns:
        df['Cart_x_Engagement'] = df['Items_In_Cart'] * df['Engagement_Score']
        df['Cart_x_Reviews'] = df['Items_In_Cart'] * df['Reviews_Read']
        df['Cart_x_Price'] = df['Items_In_Cart'] * df['Price']
        df['Cart_x_Discount'] = df['Items_In_Cart'] * df['Discount']
        df['Cart_x_Campaign'] = df['Items_In_Cart'] * df['Is_Campaign']
        df['Cart_x_Mobile'] = df['Items_In_Cart'] * df['Mobile_User']
        df['Cart_x_Evening'] = df['Items_In_Cart'] * df['Evening_Shopping']
        df['Full_Cart_High_Eng'] = df['Cart_Full'] * df['High_Engagement']
        df['Many_Items_High_Eng'] = df['Many_Items'] * df['High_Engagement']
        df['Many_Items_Many_Reviews'] = df['Many_Items'] * df['Many_Reviews']
        if 'Email_Interaction' in df.columns:
            df['Full_Cart_Email'] = df['Cart_Full'] * df['Email_Interaction']

    # --- CAMPAIGN INTERACTIONS ---
    if 'Email_Interaction' in df.columns:
        df['Campaign_x_Email'] = df['Is_Campaign'] * df['Email_Interaction']
    if 'Engagement_Score' in df.columns:
        df['Campaign_x_Engagement'] = df['Is_Campaign'] * df['Engagement_Score']
    if 'Reviews_Read' in df.columns:
        df['Campaign_x_Reviews'] = df['Is_Campaign'] * df['Reviews_Read']
    if 'Items_In_Cart' in df.columns:
        df['Campaign_x_Items'] = df['Is_Campaign'] * df['Items_In_Cart']
    if 'Mobile_User' in df.columns:
        df['Campaign_x_Mobile'] = df['Is_Campaign'] * df['Mobile_User']
    if 'Evening_Shopping' in df.columns:
        df['Campaign_x_Evening'] = df['Is_Campaign'] * df['Evening_Shopping']
    if 'Discount' in df.columns:
        df['Campaign_x_Discount'] = df['Is_Campaign'] * df['Discount']
        df['Campaign_x_HighDiscount'] = df['Is_Campaign'] * (df['Discount'] > 20).astype(int)

    # --- COMPLEX INTERACTIONS ---
    # These are combinations we thought might be predictive
    if 'Items_In_Cart' in df.columns and 'Engagement_Score' in df.columns:
        df['Power_User'] = ((df['Items_In_Cart'] >= 3) & (df['Engagement_Score'] > df['Engagement_Score'].quantile(0.75))).astype(int)
        df['Engagement_Cart_Rate'] = df['Items_In_Cart'] / (df['Engagement_Score'] + 1)
    if 'Reviews_Read' in df.columns and 'Items_In_Cart' in df.columns:
        df['Review_Cart_Ratio'] = df['Reviews_Read'] / (df['Items_In_Cart'] + 1)
        df['High_Research_Low_Cart'] = ((df['Reviews_Read'] >= 3) & (df['Items_In_Cart'] <= 2)).astype(int)
    if 'Email_Interaction' in df.columns and 'Items_In_Cart' in df.columns:
        df['Email_Campaign_Items'] = df['Email_Interaction'] * df['Is_Campaign'] * df['Items_In_Cart']
    if 'Discount' in df.columns and 'Items_In_Cart' in df.columns:
        df['Discount_Efficiency'] = ((df['Discount'] > 0) & (df['Items_In_Cart'] > 0)).astype(int)
        df['High_Discount_Many_Items'] = ((df['Discount'] >= 20) & (df['Items_In_Cart'] >= 3)).astype(int)

    # --- TARGET ENCODING ---
    # This helped quite a bit, encodes categories by their mean purchase rate
    if is_train and target is not None:
        target_encodings = {}
        global_mean = df['Purchase'].mean()
        for col in ['Device_Type', 'Time_of_Day', 'Category', 'Payment_Method', 'Referral_Source']:
            if col in df.columns:
                means = df.groupby(col)['Purchase'].mean()
                target_encodings[col] = means
                df[f'{col}_Target'] = df[col].map(means).fillna(global_mean)
                counts = df.groupby(col)['Purchase'].count()
                target_encodings[f'{col}_Count'] = counts
                df[f'{col}_Count'] = df[col].map(counts).fillna(0)
    else:
        if target_encodings:
            global_mean = 0.37  # approx mean from train
            for col in ['Device_Type', 'Time_of_Day', 'Category', 'Payment_Method', 'Referral_Source']:
                if col in target_encodings:
                    df[f'{col}_Target'] = df[col].map(target_encodings[col]).fillna(global_mean)
                if f'{col}_Count' in target_encodings:
                    df[f'{col}_Count'] = df[col].map(target_encodings[f'{col}_Count']).fillna(0)

    # --- AGE FEATURES ---
    if 'Age' in df.columns:
        df['Young_User'] = (df['Age'] < 25).astype(int)
        df['Young_Adult'] = ((df['Age'] >= 25) & (df['Age'] < 35)).astype(int)
        df['Middle_Age'] = ((df['Age'] >= 35) & (df['Age'] < 50)).astype(int)
        df['Senior_User'] = (df['Age'] >= 50).astype(int)
        df['Age_Normalized'] = df['Age'] / 100.0
        df['Age_Squared'] = df['Age_Normalized'] ** 2
        df['Age_Log'] = np.log1p(df['Age'])
        age_bins = pd.cut(df['Age'], bins=[0, 20, 25, 30, 35, 40, 50, 100], labels=[0,1,2,3,4,5,6])
        df['Age_Group_Detailed'] = age_bins.cat.codes
        df.loc[df['Age_Group_Detailed'] == -1, 'Age_Group_Detailed'] = 3

    # --- SOCIOECONOMIC FEATURES ---
    if 'Socioeconomic_Status_Score' in df.columns:
        df['SES_Normalized'] = df['Socioeconomic_Status_Score'] / df['Socioeconomic_Status_Score'].max()
        df['SES_Squared'] = df['Socioeconomic_Status_Score'] ** 2
        df['SES_Log'] = np.log1p(df['Socioeconomic_Status_Score'])
        for q in [0.25, 0.5, 0.75]:
            df[f'SES_Above_Q{int(q*100)}'] = (df['Socioeconomic_Status_Score'] > df['Socioeconomic_Status_Score'].quantile(q)).astype(int)

    # --- CATEGORY ONE-HOT ---
    if 'Category' in df.columns:
        for cat_val in range(5):
            df[f'Category_{cat_val}'] = (df['Category'] == cat_val).astype(int)

    # Remove columns we don't want as features
    exclude_cols = ['Purchase', 'Session_ID', 'id', 'Time_of_Day', 'Device_Type',
                    'Payment_Method', 'Referral_Source', 'PM_RS_Combo', 'Price_Sine', 'Campaign_Period']
    feature_cols = [col for col in df.columns if col not in exclude_cols]

    # Convert any remaining object columns
    for col in feature_cols:
        if df[col].dtype == 'object':
            df[col] = pd.factorize(df[col])[0]

    if is_train:
        return df[feature_cols], target, feature_cols, target_encodings
    else:
        return df[feature_cols], ids, feature_cols


# =============================================================================
# CREATE FEATURES
# =============================================================================
print("\nCreating features...")
X_train_full, y_train_full, feature_names, target_encodings = create_features(train, is_train=True)
X_test_full, test_ids, _ = create_features(test, target_encodings=target_encodings, is_train=False)

train_days = train["Day"].values
print(f"Created {len(feature_names)} features")

# Free up memory
del train, test
gc.collect()


# =============================================================================
# VALIDATION SPLIT
# We use a temporal split instead of random CV because we want to
# simulate predicting future purchases from past data
# =============================================================================
day_split = 50
mask_tr = train_days <= day_split
mask_val = train_days > day_split

X_tr = X_train_full[mask_tr]
y_tr = y_train_full[mask_tr]
X_val = X_train_full[mask_val]
y_val = y_train_full[mask_val]

# For handling class imbalance
scale_pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()

print(f"Train: {X_tr.shape}, Validation: {X_val.shape}")
print(f"Class imbalance ratio: {scale_pos_weight:.2f}")


# =============================================================================
# MODEL TRAINING FUNCTION
# We use 5 different models and average their predictions
# CatBoost was the best single model by far
# =============================================================================
def train_one_seed(seed, full_train=False):
    """
    Trains all 5 models with a given random seed.
    Returns probability predictions from each model.
    """
    np.random.seed(seed)

    if full_train:
        Xfit, yfit = X_train_full, y_train_full
        Xpred = X_test_full
    else:
        Xfit, yfit = X_tr, y_tr
        Xpred = X_val

    # 1. XGBoost
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        max_depth=7,
        learning_rate=0.01,
        n_estimators=1200,
        min_child_weight=2,
        subsample=0.85,
        colsample_bytree=0.85,
        gamma=0.2,
        reg_alpha=0.2,
        reg_lambda=1.5,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        n_jobs=-1
    )
    xgb_model.fit(Xfit, yfit, verbose=False)
    p_xgb = xgb_model.predict_proba(Xpred)[:, 1]

    # 2. LightGBM
    lgb_model = lgb.LGBMClassifier(
        objective="binary",
        num_leaves=40,
        learning_rate=0.01,
        n_estimators=1200,
        min_child_samples=15,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.2,
        reg_lambda=1.5,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        verbose=-1,
        n_jobs=-1
    )
    lgb_model.fit(Xfit, yfit)
    p_lgb = lgb_model.predict_proba(Xpred)[:, 1]

    # 3. CatBoost - this was our best single model
    cat_model = CatBoostClassifier(
        iterations=1200,
        learning_rate=0.01,
        depth=8,
        l2_leaf_reg=4,
        random_seed=seed,
        verbose=False,
        scale_pos_weight=scale_pos_weight
    )
    cat_model.fit(Xfit, yfit, verbose=False)
    p_cat = cat_model.predict_proba(Xpred)[:, 1]

    # 4. ExtraTrees
    et_model = ExtraTreesClassifier(
        n_estimators=600,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight='balanced',
        random_state=seed,
        n_jobs=-1
    )
    et_model.fit(Xfit, yfit)
    p_et = et_model.predict_proba(Xpred)[:, 1]

    # 5. HistGradientBoosting - added this late, helped a bit
    hgb_model = HistGradientBoostingClassifier(
        max_iter=500,
        max_depth=8,
        learning_rate=0.02,
        l2_regularization=1.0,
        random_state=seed
    )
    hgb_model.fit(Xfit, yfit)
    p_hgb = hgb_model.predict_proba(Xpred)[:, 1]

    return p_xgb, p_lgb, p_cat, p_et, p_hgb


# =============================================================================
# TRAIN ON VALIDATION SET TO FIND BEST WEIGHTS
# =============================================================================
print(f"\nTraining {N_SEEDS} seeds x 5 models on validation split...")
val_preds = []

for i, seed in enumerate(SEEDS):
    print(f"  Seed {seed} ({i + 1}/{N_SEEDS})")
    preds = train_one_seed(seed, full_train=False)
    val_preds.append(np.column_stack(preds))

val_preds = np.array(val_preds)  # shape: (25, n_val, 5)

# Average across seeds for each model
xgb_val = val_preds[:, :, 0].mean(axis=0)
lgb_val = val_preds[:, :, 1].mean(axis=0)
cat_val = val_preds[:, :, 2].mean(axis=0)
et_val = val_preds[:, :, 3].mean(axis=0)
hgb_val = val_preds[:, :, 4].mean(axis=0)

print("Averaged predictions across seeds")


# =============================================================================
# OPTIMIZE ENSEMBLE WEIGHTS AND THRESHOLD
# We do 3 passes: coarse, fine, ultra-fine
# This takes a while but finds good weights
# =============================================================================
print("\nOptimizing ensemble weights and threshold (3 passes)...")

best_f1 = 0
best_weights = (0.08, 0.08, 0.55, 0.15, 0.14)  # initial guess
best_threshold = 0.56


def frange(start, stop, step):
    """Float range generator"""
    x = start
    while x <= stop + 1e-8:
        yield round(x, 5)
        x += step


# Pass 1: Coarse search
print("  Pass 1: coarse search")
for w1 in frange(0.02, 0.15, 0.03):      # XGB
    for w2 in frange(0.02, 0.20, 0.03):  # LGB
        for w3 in frange(0.35, 0.75, 0.05):  # CAT (we knew this would be high)
            for w4 in frange(0.05, 0.25, 0.03):  # ET
                w5 = 1 - w1 - w2 - w3 - w4  # HGB
                if w5 < 0.02 or w5 > 0.30:
                    continue

                ensemble = w1 * xgb_val + w2 * lgb_val + w3 * cat_val + w4 * et_val + w5 * hgb_val
                for thr in frange(0.50, 0.65, 0.01):
                    f1 = f1_score(y_val, (ensemble >= thr).astype(int))
                    if f1 > best_f1:
                        best_f1 = f1
                        best_weights = (w1, w2, w3, w4, w5)
                        best_threshold = thr

print(f"    Best coarse F1: {best_f1:.5f}")

# Pass 2: Fine search around best coarse values
print("  Pass 2: fine search")
w1_c, w2_c, w3_c, w4_c, _ = best_weights
thr_c = best_threshold

for w1 in frange(max(0.01, w1_c - 0.04), min(0.20, w1_c + 0.04), 0.01):
    for w2 in frange(max(0.01, w2_c - 0.04), min(0.25, w2_c + 0.04), 0.01):
        for w3 in frange(max(0.30, w3_c - 0.08), min(0.80, w3_c + 0.08), 0.02):
            for w4 in frange(max(0.02, w4_c - 0.04), min(0.30, w4_c + 0.04), 0.01):
                w5 = 1 - w1 - w2 - w3 - w4
                if w5 < 0.01 or w5 > 0.35:
                    continue

                ensemble = w1 * xgb_val + w2 * lgb_val + w3 * cat_val + w4 * et_val + w5 * hgb_val
                for thr in frange(max(0.45, thr_c - 0.08), min(0.70, thr_c + 0.08), 0.002):
                    f1 = f1_score(y_val, (ensemble >= thr).astype(int))
                    if f1 > best_f1:
                        best_f1 = f1
                        best_weights = (w1, w2, w3, w4, w5)
                        best_threshold = thr

print(f"    Best fine F1: {best_f1:.5f}")

# Pass 3: Ultra-fine search
print("  Pass 3: ultra-fine search")
w1_f, w2_f, w3_f, w4_f, _ = best_weights
thr_f = best_threshold

for w1 in frange(max(0.005, w1_f - 0.015), min(0.25, w1_f + 0.015), 0.005):
    for w2 in frange(max(0.005, w2_f - 0.015), min(0.30, w2_f + 0.015), 0.005):
        for w3 in frange(max(0.25, w3_f - 0.04), min(0.85, w3_f + 0.04), 0.01):
            for w4 in frange(max(0.01, w4_f - 0.015), min(0.35, w4_f + 0.015), 0.005):
                w5 = 1 - w1 - w2 - w3 - w4
                if w5 < 0.005 or w5 > 0.40:
                    continue

                ensemble = w1 * xgb_val + w2 * lgb_val + w3 * cat_val + w4 * et_val + w5 * hgb_val
                for thr in frange(max(0.40, thr_f - 0.025), min(0.75, thr_f + 0.025), 0.0001):
                    f1 = f1_score(y_val, (ensemble >= thr).astype(int))
                    if f1 > best_f1:
                        best_f1 = f1
                        best_weights = (w1, w2, w3, w4, w5)
                        best_threshold = thr

print(f"\nFinal optimized values:")
print(f"  F1 score: {best_f1:.5f}")
print(f"  Weights: XGB={best_weights[0]:.4f}, LGB={best_weights[1]:.4f}, "
      f"CAT={best_weights[2]:.4f}, ET={best_weights[3]:.4f}, HGB={best_weights[4]:.4f}")
print(f"  Threshold: {best_threshold:.5f}")


# =============================================================================
# FINAL TRAINING WITH QUADRUPLE BATCH AVERAGING
# This is overkill but we wanted to squeeze out every bit of performance
# We train 4 times with different seed orderings and average everything
# =============================================================================
print(f"\nFinal training: {N_SEEDS} seeds x 4 batches x 5 models")
print("This will take a while (~1 hour)...")

batch1, batch2, batch3, batch4 = [], [], [], []

# Batch 1: normal order
print("  Batch 1/4 (normal order)")
for i, seed in enumerate(SEEDS):
    if i % 5 == 0:
        print(f"    Processing seed {seed}...")
    preds = train_one_seed(seed, full_train=True)
    batch1.append(np.column_stack(preds))

# Batch 2: reversed order
print("  Batch 2/4 (reversed order)")
for i, seed in enumerate(SEEDS[::-1]):
    if i % 5 == 0:
        print(f"    Processing seed {seed}...")
    preds = train_one_seed(seed, full_train=True)
    batch2.append(np.column_stack(preds))

# Batch 3: middle-first order
SEEDS_MID = SEEDS[N_SEEDS // 2:] + SEEDS[:N_SEEDS // 2]
print("  Batch 3/4 (middle-first order)")
for i, seed in enumerate(SEEDS_MID):
    if i % 5 == 0:
        print(f"    Processing seed {seed}...")
    preds = train_one_seed(seed, full_train=True)
    batch3.append(np.column_stack(preds))

# Batch 4: alternating order
SEEDS_ALT = SEEDS[::2] + SEEDS[1::2]
print("  Batch 4/4 (alternating order)")
for i, seed in enumerate(SEEDS_ALT):
    if i % 5 == 0:
        print(f"    Processing seed {seed}...")
    preds = train_one_seed(seed, full_train=True)
    batch4.append(np.column_stack(preds))

# Convert to arrays
batch1 = np.array(batch1)
batch2 = np.array(batch2)
batch3 = np.array(batch3)
batch4 = np.array(batch4)

# Quadruple average for each model
xgb_final = (batch1[:, :, 0].mean(0) + batch2[:, :, 0].mean(0) +
             batch3[:, :, 0].mean(0) + batch4[:, :, 0].mean(0)) / 4
lgb_final = (batch1[:, :, 1].mean(0) + batch2[:, :, 1].mean(0) +
             batch3[:, :, 1].mean(0) + batch4[:, :, 1].mean(0)) / 4
cat_final = (batch1[:, :, 2].mean(0) + batch2[:, :, 2].mean(0) +
             batch3[:, :, 2].mean(0) + batch4[:, :, 2].mean(0)) / 4
et_final = (batch1[:, :, 3].mean(0) + batch2[:, :, 3].mean(0) +
            batch3[:, :, 3].mean(0) + batch4[:, :, 3].mean(0)) / 4
hgb_final = (batch1[:, :, 4].mean(0) + batch2[:, :, 4].mean(0) +
             batch3[:, :, 4].mean(0) + batch4[:, :, 4].mean(0)) / 4

# Final ensemble prediction
test_proba = (
    best_weights[0] * xgb_final +
    best_weights[1] * lgb_final +
    best_weights[2] * cat_final +
    best_weights[3] * et_final +
    best_weights[4] * hgb_final
)

test_pred = (test_proba >= best_threshold).astype(int)

print(f"\nPredictions complete!")
print(f"  Total samples: {len(test_pred)}")
print(f"  Predicted purchases: {test_pred.sum()} ({test_pred.mean() * 100:.2f}%)")


# =============================================================================
# SAVE SUBMISSION
# =============================================================================
submission = pd.DataFrame({
    "id": test_ids,
    "Purchase": test_pred
})

output_file = "submission_v7_9.csv"
submission.to_csv(output_file, index=False)

print(f"\nSaved to {output_file}")
print(submission.head())

print("\n" + "=" * 70)
print("DONE!")
print(f"Validation F1: {best_f1:.5f}")
print(f"Models: 5 x {N_SEEDS} seeds x 4 batches = {5 * N_SEEDS * 4} total fits")
print("=" * 70)
