# Market Basket Analysis
## Introduction
Market Basket Analysis (MBA) is a data mining technique used to discover associations between items purchased together by customers. It's commonly used in retail to identify product bundles for promotions, store layouts, or recommendations (think "customers who bought this also bought that").

This notebook uses a **simulated dataset** to demonstrate MBA step-by-step. We'll generate fake transaction data, perform Exploratory Data Analysis (EDA), apply the Apriori algorithm for association rules, and visualize results.

**Why this notebook?**  
- It's designed for intermediate learners new to Python data analysis and machine learning (ML).  
- We'll explain each step in simple terms, add code comments, and define key concepts.  
- No real data is used—everything is simulated for privacy and reproducibility.  

**Prerequisites:**  
- Basic Python knowledge (e.g., variables, loops).  
- Install libraries if needed: Run `pip install pandas numpy matplotlib seaborn mlxtend adjustText` in your terminal.  
- We're using Jupyter Notebook for interactive code and visuals.  

**Key ML Concept:** Association Rule Mining  
This is an unsupervised ML technique (no labels needed) to find patterns in transactional data. The Apriori algorithm is a popular method that identifies frequent itemsets and generates rules based on metrics like support, confidence, and lift.

---

## Section 1: Generating the Simulated Dataset

### Why are we doing this?  
Real transaction data might be sensitive or unavailable, so we simulate it. This creates a DataFrame with customer demographics and product purchases, mimicking real-world buying patterns (e.g., higher income customers buy more essentials).  

### Beginner Tip!  
Simulation helps test ideas without real data. Use `np.random` for randomness, but set a seed (`np.random.seed(42)`) for reproducible results—great for debugging!


```python
import warnings
import sys
if not sys.warnoptions:
    warnings.simplefilter("ignore")

import pandas as pd  # Library for data manipulation (DataFrames)
import numpy as np   # Library for numerical operations (arrays, random numbers)

# Set random seed for reproducibility—ensures the same "random" results every time
np.random.seed(42)

# Number of customers to simulate
n_customers = 1000

# Generate customer demographic data
customer_data = {
    'CustomerID': range(1, n_customers + 1),  # Unique IDs from 1 to 1000
    'Age': np.random.randint(18, 65, size=n_customers),  # Random ages between 18 and 64
    'Gender': np.random.choice(['Male', 'Female'], size=n_customers),  # Randomly assign gender
    'Income': np.random.randint(20000, 120000, size=n_customers)  # Random incomes between 20k and 120k
}

# Create a DataFrame from the dictionary
customer_df = pd.DataFrame(customer_data)

# List of specific product names (our "items" in the market basket)
products = ['Milk', 'Bread', 'Eggs', 'Butter', 'Cheese', 'Chicken Breast', 'Ground Beef', 
            'Orange Juice', 'Bananas', 'Apples', 'Toilet Paper', 'Shampoo', 'Conditioner', 
            'Laundry Detergent', 'Dish Soap', 'Pasta', 'Tomato Sauce', 'Frozen Pizza', 'Cereal', 'Coffee']

# Initialize an empty list to store each customer's basket (transactions)
transactions = []

# Simulate purchasing patterns based on demographics and product correlations
for i in range(n_customers):
    age = customer_df.loc[i, 'Age']      # Get age for this customer
    gender = customer_df.loc[i, 'Gender']  # Get gender
    income = customer_df.loc[i, 'Income']  # Get income
    
    # Base probabilities for each product purchase (0 or 1, like bought or not)
    basket = np.zeros(len(products))  # Array of zeros, one for each product
    
    # Core essential items (higher base probability of purchase)
    essentials = ['Milk', 'Bread', 'Eggs', 'Bananas', 'Toilet Paper']
    for prod in essentials:
        index = products.index(prod)  # Find product's position in the list
        # Use binomial distribution: 1 trial, probability 0.6 if income >30k, else 0.4
        basket[index] = np.random.binomial(1, 0.6 if income > 30000 else 0.4)
    
    # Strong pairwise associations: If one is bought, high chance of the other
    # Example: Milk often with Bread
    if basket[products.index('Milk')] == 1:
        basket[products.index('Bread')] = np.random.binomial(1, 0.8)
    if basket[products.index('Pasta')] == 1:
        basket[products.index('Tomato Sauce')] = np.random.binomial(1, 0.9)
    if basket[products.index('Shampoo')] == 1:
        basket[products.index('Conditioner')] = np.random.binomial(1, 0.85)
    
    # Specific demographic-driven purchases with associations
    if age < 30:  # Younger customers: More convenience foods
        basket[products.index('Frozen Pizza')] = np.random.binomial(1, 0.5)
        # If pizza bought, high chance of orange juice
        basket[products.index('Orange Juice')] = np.random.binomial(1, 0.7) if basket[products.index('Frozen Pizza')] == 1 else 0
    if age > 50:  # Older customers: More health-conscious
        basket[products.index('Orange Juice')] = np.random.binomial(1, 0.5)
        # If juice bought, high chance of coffee
        basket[products.index('Coffee')] = np.random.binomial(1, 0.7) if basket[products.index('Orange Juice')] == 1 else 0
    
    # Append this customer's basket to the transactions list
    transactions.append(basket)

# Create a DataFrame from transactions, with products as columns
transactions_df = pd.DataFrame(transactions, columns=products)
transactions_df['CustomerID'] = customer_df['CustomerID']  # Add CustomerID column

# Merge customer demographics with transactions
market_basket = pd.merge(customer_df, transactions_df, on='CustomerID')

# (Optional: Save to CSV for reuse, but we'll use the DataFrame directly)
# market_basket.to_csv('market_basket.csv', index=False)
```

### Explanation of Output  
This code generates a DataFrame `market_basket` with 1000 rows (customers) and 24 columns (demographics + products). Each product column is binary: 1 if bought, 0 otherwise. No output is printed yet—we'll explore it next.  

### Insights  
- Simulation introduces realistic biases (e.g., age/income affect purchases).  
- Watch out for: Binomial distribution simulates "yes/no" decisions—perfect for baskets. If results seem off, tweak probabilities.

---

## Section 2: Loading and Previewing the Data

### Why are we doing this?  
To verify the data looks correct. In a real notebook, you'd load from CSV; here, we use the generated DataFrame.  

### Beginner Tip!  
Always preview data with `.head()` to spot issues early. Pandas' `read_csv` is great for loading files—handle large files in chunks if needed.


```python
# Instead of reading from CSV, use the generated DataFrame
data = market_basket  # Rename for consistency with original code

# Display the first 5 rows
data.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>CustomerID</th>
      <th>Age</th>
      <th>Gender</th>
      <th>Income</th>
      <th>Milk</th>
      <th>Bread</th>
      <th>Eggs</th>
      <th>Butter</th>
      <th>Cheese</th>
      <th>Chicken Breast</th>
      <th>...</th>
      <th>Toilet Paper</th>
      <th>Shampoo</th>
      <th>Conditioner</th>
      <th>Laundry Detergent</th>
      <th>Dish Soap</th>
      <th>Pasta</th>
      <th>Tomato Sauce</th>
      <th>Frozen Pizza</th>
      <th>Cereal</th>
      <th>Coffee</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>56</td>
      <td>Male</td>
      <td>49241</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>46</td>
      <td>Female</td>
      <td>116214</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>32</td>
      <td>Female</td>
      <td>64569</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>60</td>
      <td>Female</td>
      <td>31745</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>25</td>
      <td>Male</td>
      <td>46029</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 24 columns</p>
</div>



### Output Explanation  
A table with columns like CustomerID, Age, Gender, Income, and binary product columns (e.g., Milk=1 means bought). Example:  
- Row 0: Customer 1, Age 56, Male, Income 49241, Bought Milk (1), Bread (1), Toilet Paper (1), etc.  

This confirms the data structure: Wide format for easy analysis.

### Insights  
- Data is tidy: One row per customer/transaction.  
- Binary format is ideal for association rules (Apriori expects True/False or 0/1).

---

## Section 3: Exploratory Data Analysis (EDA)

### Why are we doing this?  
EDA helps understand data distributions before modeling. Visualize demographics to see if simulation makes sense.  

### Beginner Tip!  
Suppress warnings with `warnings.filterwarnings('ignore')` for clean output. Use Seaborn (built on Matplotlib) for pretty plots—easier than plain Matplotlib.


```python
import matplotlib.pyplot as plt  # Base plotting library
import seaborn as sns            # Advanced visualization (nicer plots)
import warnings
warnings.filterwarnings('ignore')  # Hide non-critical warnings

# Plot demographic distributions
fig, axes = plt.subplots(1, 3, figsize=(18, 5))  # Create a figure with 3 subplots side-by-side

# Age histogram: Shows distribution in bins
sns.histplot(data['Age'], bins=15, ax=axes[0], color='skyblue')
axes[0].set_title('Age Distribution')  # Add title

# Gender count plot: Bar chart of counts
sns.countplot(x='Gender', data=data, ax=axes[1], palette='pastel')
axes[1].set_title('Gender Distribution')

# Income histogram
sns.histplot(data['Income'], bins=20, ax=axes[2], color='lightgreen')
axes[2].set_title('Income Distribution')

plt.show()  # Display the plots
```


    
![png](Market-basket_files/Market-basket_5_0.png)
    


### Output Explanation  
- Three plots: Age (uniform 18-64), Gender (roughly equal Male/Female), Income (uniform 20k-120k).  
No surprises—matches our random simulation.

### Insights  
- Uniform distributions are artificial; real data might skew (e.g., more young shoppers).  
- Tip: If data is skewed, consider transformations for ML models.

---

### Next EDA Step: Top Frequent Items

### Why are we doing this?  
Identify popular products—basis for associations.  

### Beginner Tip!  
Sum binary columns to get frequencies. Sort and slice for top N—efficient with Pandas.


```python
# Calculate the total count of each item (sum across rows, since 1=bought)
item_counts = transactions_df.drop(columns='CustomerID').sum()  # Exclude ID, sum others

# Sort by frequency descending
sorted_item_counts = item_counts.sort_values(ascending=False)

# Select top 10
top_10_items = sorted_item_counts.head(10)

# Plot as bar chart
plt.figure(figsize=(6, 4))  # Set figure size
plt.bar(x=top_10_items.index, height=top_10_items.values, color="skyblue")
plt.xlabel('Items')  # Label x-axis
plt.ylabel('Frequency')  # Label y-axis
plt.title('Top 10 Frequent Items')
plt.xticks(rotation=45, ha='right')  # Rotate labels for readability
plt.tight_layout()  # Adjust layout to fit
plt.show()
```


    
![png](Market-basket_files/Market-basket_7_0.png)
    


### Output Explanation  
Bar chart showing top items like Bread (high freq), Milk, etc. Reflects our essentials bias.

### Insights  
- Essentials dominate—makes sense. Low freq items might not form rules (low support).

---

## Section 4: Mining Association Rules with Apriori

### Why are we doing this?  
To find rules like "If Milk, then Bread". Apriori finds frequent itemsets, then generates rules.  

### Key ML Concepts  
- **Frequent Itemsets:** Combinations bought together often (min_support=0.05 means in at least 5% transactions).  
- **Association Rules:** If A then B, measured by:  
  - Support: % transactions with both.  
  - Confidence: % of A transactions that include B.  
  - Lift: How much more likely B is with A ( >1 = positive association).  
- Library: mlxtend (machine learning extensions) for Apriori.

### Beginner Tip!  
Apriori works on binary data. Set min_support low for small datasets. Warning: Large data can be slow—optimize with max_len for pair-wise only.


```python
from mlxtend.frequent_patterns import apriori, association_rules  # Apriori and rule generation functions

# Prepare data: Drop CustomerID, keep binary items
transaction_items = transactions_df.drop('CustomerID', axis=1)

# Generate frequent itemsets (min_support=0.05, focus on pairs)
frequent_itemsets = apriori(transaction_items, min_support=0.05, use_colnames=True)

# Generate rules (metric=lift >1 for positive associations)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

# Filter to pairwise rules only (1 antecedent, 1 consequent)
rules = rules[rules['antecedents'].apply(lambda x: len(x)) == 1]
rules = rules[rules['consequents'].apply(lambda x: len(x)) == 1]
```

    c:\Users\Shark\anaconda3\Lib\site-packages\mlxtend\frequent_patterns\fpcommon.py:161: DeprecationWarning: DataFrames with non-bool types result in worse computationalperformance and their support might be discontinued in the future.Please use a DataFrame with bool type
      warnings.warn(
    

### Output Explanation  
No printed output yet—`rules` is a DataFrame with columns like antecedents, consequents, support, etc. (Note: Ignore deprecation warning; it's about bool types.)

### Insights  
- Why filter pairs? Simpler for beginners; real analysis might include larger sets.  
- Tip: If no rules, lower min_support.

---

### Displaying Top Rules by Confidence


```python
# Sort by confidence descending
rules = rules.sort_values(by='confidence', ascending=False)

# Display top 10: Key columns only
display(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>antecedents</th>
      <th>consequents</th>
      <th>support</th>
      <th>confidence</th>
      <th>lift</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>31</th>
      <td>(Coffee)</td>
      <td>(Orange Juice)</td>
      <td>0.116</td>
      <td>1.000000</td>
      <td>4.201681</td>
    </tr>
    <tr>
      <th>1</th>
      <td>(Milk)</td>
      <td>(Bread)</td>
      <td>0.474</td>
      <td>0.811644</td>
      <td>1.117967</td>
    </tr>
    <tr>
      <th>17</th>
      <td>(Frozen Pizza)</td>
      <td>(Bread)</td>
      <td>0.093</td>
      <td>0.756098</td>
      <td>1.041457</td>
    </tr>
    <tr>
      <th>29</th>
      <td>(Frozen Pizza)</td>
      <td>(Orange Juice)</td>
      <td>0.093</td>
      <td>0.756098</td>
      <td>3.176881</td>
    </tr>
    <tr>
      <th>14</th>
      <td>(Toilet Paper)</td>
      <td>(Bread)</td>
      <td>0.437</td>
      <td>0.738176</td>
      <td>1.016771</td>
    </tr>
    <tr>
      <th>13</th>
      <td>(Eggs)</td>
      <td>(Bread)</td>
      <td>0.447</td>
      <td>0.737624</td>
      <td>1.016011</td>
    </tr>
    <tr>
      <th>19</th>
      <td>(Coffee)</td>
      <td>(Bread)</td>
      <td>0.085</td>
      <td>0.732759</td>
      <td>1.009309</td>
    </tr>
    <tr>
      <th>0</th>
      <td>(Bread)</td>
      <td>(Milk)</td>
      <td>0.474</td>
      <td>0.652893</td>
      <td>1.117967</td>
    </tr>
    <tr>
      <th>11</th>
      <td>(Coffee)</td>
      <td>(Milk)</td>
      <td>0.073</td>
      <td>0.629310</td>
      <td>1.077586</td>
    </tr>
    <tr>
      <th>2</th>
      <td>(Milk)</td>
      <td>(Eggs)</td>
      <td>0.364</td>
      <td>0.623288</td>
      <td>1.028528</td>
    </tr>
  </tbody>
</table>
</div>


### Output Explanation  
Table: E.g., (Coffee) -> (Orange Juice): Support 0.116, Confidence 1.0 (100%!), Lift 4.20 (strong association). Reflects our simulation (older customers link these).

### Insights  
- High confidence: Reliable predictions. High lift: Useful for business (e.g., bundle Coffee with Juice).

---

### More Rule Displays: By Index and By Lift


```python
# Sort by original index
sorted_rules_by_index = rules.sort_index()
display(sorted_rules_by_index[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))

# Sort by lift descending
sorted_rules_by_lift = rules.sort_values(by='lift', ascending=False)
display(sorted_rules_by_lift[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>antecedents</th>
      <th>consequents</th>
      <th>support</th>
      <th>confidence</th>
      <th>lift</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>(Bread)</td>
      <td>(Milk)</td>
      <td>0.474</td>
      <td>0.652893</td>
      <td>1.117967</td>
    </tr>
    <tr>
      <th>1</th>
      <td>(Milk)</td>
      <td>(Bread)</td>
      <td>0.474</td>
      <td>0.811644</td>
      <td>1.117967</td>
    </tr>
    <tr>
      <th>2</th>
      <td>(Milk)</td>
      <td>(Eggs)</td>
      <td>0.364</td>
      <td>0.623288</td>
      <td>1.028528</td>
    </tr>
    <tr>
      <th>3</th>
      <td>(Eggs)</td>
      <td>(Milk)</td>
      <td>0.364</td>
      <td>0.600660</td>
      <td>1.028528</td>
    </tr>
    <tr>
      <th>4</th>
      <td>(Orange Juice)</td>
      <td>(Milk)</td>
      <td>0.144</td>
      <td>0.605042</td>
      <td>1.036031</td>
    </tr>
    <tr>
      <th>5</th>
      <td>(Milk)</td>
      <td>(Orange Juice)</td>
      <td>0.144</td>
      <td>0.246575</td>
      <td>1.036031</td>
    </tr>
    <tr>
      <th>6</th>
      <td>(Toilet Paper)</td>
      <td>(Milk)</td>
      <td>0.350</td>
      <td>0.591216</td>
      <td>1.012357</td>
    </tr>
    <tr>
      <th>7</th>
      <td>(Milk)</td>
      <td>(Toilet Paper)</td>
      <td>0.350</td>
      <td>0.599315</td>
      <td>1.012357</td>
    </tr>
    <tr>
      <th>8</th>
      <td>(Milk)</td>
      <td>(Frozen Pizza)</td>
      <td>0.074</td>
      <td>0.126712</td>
      <td>1.030182</td>
    </tr>
    <tr>
      <th>9</th>
      <td>(Frozen Pizza)</td>
      <td>(Milk)</td>
      <td>0.074</td>
      <td>0.601626</td>
      <td>1.030182</td>
    </tr>
  </tbody>
</table>
</div>



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>antecedents</th>
      <th>consequents</th>
      <th>support</th>
      <th>confidence</th>
      <th>lift</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>31</th>
      <td>(Coffee)</td>
      <td>(Orange Juice)</td>
      <td>0.116</td>
      <td>1.000000</td>
      <td>4.201681</td>
    </tr>
    <tr>
      <th>30</th>
      <td>(Orange Juice)</td>
      <td>(Coffee)</td>
      <td>0.116</td>
      <td>0.487395</td>
      <td>4.201681</td>
    </tr>
    <tr>
      <th>28</th>
      <td>(Orange Juice)</td>
      <td>(Frozen Pizza)</td>
      <td>0.093</td>
      <td>0.390756</td>
      <td>3.176881</td>
    </tr>
    <tr>
      <th>29</th>
      <td>(Frozen Pizza)</td>
      <td>(Orange Juice)</td>
      <td>0.093</td>
      <td>0.756098</td>
      <td>3.176881</td>
    </tr>
    <tr>
      <th>1</th>
      <td>(Milk)</td>
      <td>(Bread)</td>
      <td>0.474</td>
      <td>0.811644</td>
      <td>1.117967</td>
    </tr>
    <tr>
      <th>0</th>
      <td>(Bread)</td>
      <td>(Milk)</td>
      <td>0.474</td>
      <td>0.652893</td>
      <td>1.117967</td>
    </tr>
    <tr>
      <th>11</th>
      <td>(Coffee)</td>
      <td>(Milk)</td>
      <td>0.073</td>
      <td>0.629310</td>
      <td>1.077586</td>
    </tr>
    <tr>
      <th>10</th>
      <td>(Milk)</td>
      <td>(Coffee)</td>
      <td>0.073</td>
      <td>0.125000</td>
      <td>1.077586</td>
    </tr>
    <tr>
      <th>17</th>
      <td>(Frozen Pizza)</td>
      <td>(Bread)</td>
      <td>0.093</td>
      <td>0.756098</td>
      <td>1.041457</td>
    </tr>
    <tr>
      <th>16</th>
      <td>(Bread)</td>
      <td>(Frozen Pizza)</td>
      <td>0.093</td>
      <td>0.128099</td>
      <td>1.041457</td>
    </tr>
  </tbody>
</table>
</div>


### Output Explanation  
Similar tables, different sorts. By lift: Coffee-Orange Juice tops (lift 4.20)—strongest association.

### Insights  
- Sort by lift for "surprising" rules; confidence for reliable ones.

---

## Section 5: Interpreting Rules

### Why are we doing this?  
Rules need human explanation—metrics alone don't tell the story.  

From the notebook:  
- Rule: {Frozen Pizza} → {Orange Juice}: Support 0.093, Confidence 0.756, Lift 3.18. Meaning: Young customers link these; moderate association for promotions.  
- Rule: {Orange Juice} → {Coffee}: Support 0.116, Confidence 1.0, Lift 4.20. Strong for older customers.

### Beginner Tip!  
Interpret in business context: High lift = cross-sell opportunities.

### Insights  
- Simulations reveal planted associations (e.g., demographics drive rules).

---

## Section 6: Visualizing Rules

### Scatter Plot: Confidence vs Lift

### Why are we doing this?  
Visuals spot patterns (e.g., high-confidence rules with low lift).  


```python
# Simple scatter plot
sns.scatterplot(x='confidence', y='lift', data=rules, hue='support', size='support', sizes=(20, 200), alpha=0.6, palette='viridis')
plt.title('Confidence vs Lift of Association Rules')
plt.show()
```


    
![png](Market-basket_files/Market-basket_15_0.png)
    


### Output Explanation  
Scatter: Points sized/colored by support. Clusters show trade-offs (high confidence often moderate lift).

---

### Labeled Scatter Plot


```python
# Prepare labels
x = rules['confidence']
y = rules['lift']
labels = ('{}->{}'.format(list(rule[0])[0], list(rule[1])[0]) for rule in zip(rules['antecedents'], rules['consequents']))

# Plot with labels
plt.figure(figsize=(12, 6))
plt.scatter(x, y, alpha=0.7, edgecolors='w', s=100)

# Add annotations
for i, label in enumerate(labels):
    plt.annotate(label, (x.iloc[i], y.iloc[i]), fontsize=9, alpha=0.75)

plt.title('Scatter Plot of Confidence vs Lift with Rule Names')
plt.xlabel('Confidence')
plt.ylabel('Lift')
plt.show()
```


    
![png](Market-basket_files/Market-basket_17_0.png)
    


### Output Explanation  
Same scatter, now with rule labels (e.g., "Coffee->Orange Juice" at high lift).

---

### Improved Scatter with Jitter and Auto-Adjust Labels


```python
from mlxtend.frequent_patterns import apriori, association_rules
from adjustText import adjust_text
 
# Generate frequent itemsets using the Apriori algorithm (reuse previous steps)
frequent_itemsets = apriori(transaction_items, min_support=0.05, use_colnames=True, max_len=2)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)
rules = rules[rules['antecedents'].apply(lambda x: len(x)) == 1]
rules = rules[rules['consequents'].apply(lambda x: len(x)) == 1]
 
# Prepare data for scatter plot
x = rules['confidence']
y = rules['lift']
labels = ['{} -> {}'.format(list(rule[0])[0], list(rule[1])[0]) for rule in zip(rules['antecedents'], rules['consequents'])]
 
# Adding jitter to the plot to reduce overlap
np.random.seed(42)  # Set seed for reproducibility
x_jitter = x + np.random.normal(0, 0.01, size=len(x))  # Adding small noise to x-axis
y_jitter = y + np.random.normal(0, 0.01, size=len(y))  # Adding small noise to y-axis
 
# Plot the scatter plot
plt.figure(figsize=(12, 8))
plt.scatter(x_jitter, y_jitter, alpha=0.7, edgecolors='w', s=100)
 
# Add labels to each point
texts = [plt.text(x_jitter.iloc[i], y_jitter.iloc[i], label, fontsize=8) for i, label in enumerate(labels)]
 
# Use adjust_text to reduce overlaps dynamically
adjust_text(texts, arrowprops=dict(arrowstyle='->', color='red', lw=0.5))
 
# Adding title and labels
plt.title('Scatter Plot of Confidence vs Lift with Rule Names')
plt.xlabel('Confidence')
plt.ylabel('Lift')
 
# Show plot
plt.show()
```

    c:\Users\Shark\anaconda3\Lib\site-packages\mlxtend\frequent_patterns\fpcommon.py:161: DeprecationWarning: DataFrames with non-bool types result in worse computationalperformance and their support might be discontinued in the future.Please use a DataFrame with bool type
      warnings.warn(
    


    
![png](Market-basket_files/Market-basket_19_1.png)
    


### Output Explanation  
Cleaner scatter: Labels auto-adjusted with arrows; jitter reduces overlap.

### Insights  
- Visuals help prioritize rules (e.g., outliers like Coffee->Orange Juice).

---

### Heatmap of Support


```python
# Prepare for heatmap: Convert sets to strings
rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))

# Pivot: Rows=antecedents, Columns=consequents, Values=support
heatmap_data = rules.pivot_table(index='antecedents', columns='consequents', values='support', fill_value=0)

# Plot heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(heatmap_data, annot=True, cmap='YlGnBu', fmt='.2f', linewidths=0.5)
plt.title('Heatmap of Support for Association Rules')
plt.xlabel('Consequents')
plt.ylabel('Antecedents')
plt.show()
```


    
![png](Market-basket_files/Market-basket_21_0.png)
    


### Output Explanation  
Matrix: Darker cells = higher support (e.g., Milk-Bread pair strong). Symmetric for bidirectional rules.

### Insights  
- Heatmaps reveal asymmetries (e.g., A->B support same as B->A, but confidence differs).

---

## Summary and Key Takeaways for First-Time Learners
This notebook walked through simulating data, EDA, Apriori for rules, and visualizations. We found strong associations like Coffee with Orange Juice, driven by our simulation.

**Practical ML Takeaways:**  
- Association rules uncover hidden patterns—great for retail but watch for spurious correlations in real data.  
- Metrics matter: Support for frequency, Confidence for reliability, Lift for strength.  
- Common pitfalls: Overfitting to noise (use min_thresholds); computational cost (limit itemset size).  
