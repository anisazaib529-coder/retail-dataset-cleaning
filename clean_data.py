
import pandas as pd
import os

os.makedirs("cleaned_data", exist_ok=True)
# Load datasets
customers = pd.read_csv("data/customer_data.csv")
products = pd.read_csv("data/product_data.csv")
sales = pd.read_csv("data/sales_data.csv")
stores = pd.read_csv("data/store_data.csv")

# Display dataset shapes
print("Customers:", customers.shape)
print("Products:", products.shape)
print("Sales:", sales.shape)
print("Stores:", stores.shape)

# Display first five rows
print("\nCustomer Data:")
print(customers.head())

print("\nProduct Data:")
print(products.head())

print("\nSales Data:")
print(sales.head())

print("\nStore Data:")
print(stores.head())

# =================================
# DATA INSPECTION
# =================================

datasets = {
    "Customers": customers,
    "Products": products,
    "Sales": sales,
    "Stores": stores
}

for name, df in datasets.items():

    print("\n" + "=" * 40)
    print(name.upper())
    print("=" * 40)

    # Dataset information
    print("\nDataset Information:")
    df.info()

    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Duplicate rows
    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

# ==========================================
# FIND INCORRECT AND UNUSUAL VALUES
# ==========================================

print("\n========== CUSTOMER CHECKS ==========")

print("\nAge Statistics:")
print(customers["age"].describe())

print("\nGender Categories:")
print(customers["gender"].value_counts(dropna=False))

print("\nCity Categories:")
print(customers["city"].value_counts(dropna=False))


print("\n========== PRODUCT CHECKS ==========")

print("\nProduct Categories:")
print(products["category"].value_counts(dropna=False))

print("\nProduct Sizes:")
print(products["size"].value_counts(dropna=False))

print("\nProduct Seasons:")
print(products["season"].value_counts(dropna=False))

print("\nProduct Price Statistics:")
print(products[["cost_price", "list_price"]].describe())

print("\nCost Price Greater Than List Price:")
print((products["cost_price"] > products["list_price"]).sum())


print("\n========== SALES CHECKS ==========")

print("\nQuantity Statistics:")
print(sales["quantity"].describe())

print("\nDiscount Statistics:")
print(sales["discount"].describe())

print("\nReturned Values:")
print(sales["returned"].value_counts(dropna=False))

print("\nInvalid Quantities (zero or negative):")
print((sales["quantity"] <= 0).sum())

print("\nInvalid Discounts (below 0 or above 100):")
print(((sales["discount"] < 0) |
       (sales["discount"] > 100)).sum())

print("\nDate Range:")
print("Earliest:", sales["date"].min())
print("Latest:", sales["date"].max())

print("\nInvalid Dates:")
print(pd.to_datetime(
    sales["date"], errors="coerce"
).isnull().sum())

# ==========================================
# INVESTIGATE SUSPICIOUS RECORDS
# ==========================================

print("\n===== UNKNOWN PRODUCT CATEGORIES =====")

unknown_categories = products[
    products["category"] == "???"
]

print(unknown_categories.head(10))


print("\n===== PRODUCTS WITH HIGH COST =====")

expensive_products = products[
    products["cost_price"] > products["list_price"]
]

print(expensive_products.head(10))


print("\n===== CUSTOMER AGE INVESTIGATION =====")

print(customers["age"].describe())

print("\nAge below 18:")
print((customers["age"] < 18).sum())

print("\nAge above 100:")
print((customers["age"] > 100).sum())


print("\n===== PRODUCT COLORS =====")

print(products["color"].value_counts(dropna=False))


print("\n===== GENDER CATEGORIES =====")

print(customers["gender"].value_counts(dropna=False))

# ==========================================
# PART 1: CREATE CLEANING COPIES
# ==========================================

clean_customers = customers.copy()
clean_products = products.copy()
clean_sales = sales.copy()
clean_stores = stores.copy()


# ==========================================
# PART 2: FIX UNKNOWN VALUES
# ==========================================

# Replace unknown gender
clean_customers["gender"] = (
    clean_customers["gender"].replace("???", "Unknown")
)

# Replace unknown product categories
clean_products["category"] = (
    clean_products["category"].replace("???", "Unknown")
)

# Fill missing product colors
clean_products["color"] = (
    clean_products["color"].fillna("Unknown")
)


# ==========================================
# PART 3: CONVERT DATE TYPE
# ==========================================

clean_sales["date"] = pd.to_datetime(
    clean_sales["date"],
    errors="coerce"
)


# ==========================================
# PART 4: VERIFY CLEANING
# ==========================================

print("\n===== CLEANING RESULTS =====")

print("\nCustomer Gender:")
print(clean_customers["gender"].value_counts())

print("\nProduct Categories:")
print(clean_products["category"].value_counts())

print("\nProduct Colors:")
print(clean_products["color"].value_counts())

print("\nSales Date Type:")
print(clean_sales["date"].dtype)

print("\nRemaining Missing Values:")

for name, df in {
    "Customers": clean_customers,
    "Products": clean_products,
    "Sales": clean_sales,
    "Stores": clean_stores
}.items():

    print(f"\n{name}:")
    print(df.isnull().sum())

# ==========================================
# PRODUCT PRICE INVESTIGATION
# ==========================================

# Calculate profit or loss per product
clean_products["profit"] = (
    clean_products["list_price"] -
    clean_products["cost_price"]
)

# Find products with negative profit
loss_products = clean_products[
    clean_products["profit"] < 0
]

print("Products with negative profit:")
print(len(loss_products))

print("\nPercentage of affected products:")
print(
    round(
        len(loss_products) / len(clean_products) * 100,
        2
    ), "%"
)

print("\nProfit statistics:")
print(clean_products["profit"].describe())

print("\nFirst 10 products with negative profit:")
print(
    loss_products[
        ["product_id", "cost_price", "list_price", "profit"]
    ].head(10)
)

# ==========================================
# CHECK DATASET RELATIONSHIPS
# ==========================================

print("\n===== ID VALIDATION =====")

# Check customer IDs in sales
invalid_customers = clean_sales[
    clean_sales["customer_id"].notna() &
    ~clean_sales["customer_id"].isin(
        clean_customers["customer_id"]
    )
]

# Check product IDs in sales
invalid_products = clean_sales[
    ~clean_sales["product_id"].isin(
        clean_products["product_id"]
    )
]

# Check store IDs in sales
invalid_stores = clean_sales[
    ~clean_sales["store_id"].isin(
        clean_stores["store_id"]
    )
]

print("Invalid customer IDs:", len(invalid_customers))
print("Invalid product IDs:", len(invalid_products))
print("Invalid store IDs:", len(invalid_stores))

# ==========================================
# INVESTIGATE INVALID IDS
# ==========================================

print("\n===== INVALID PRODUCT IDS =====")

print(
    invalid_products[
        ["transaction_id", "product_id"]
    ].head(15)
)

print("\nUnique invalid product IDs:")
print(invalid_products["product_id"].unique())


print("\n===== INVALID STORE IDS =====")

print(
    invalid_stores[
        ["transaction_id", "store_id"]
    ].head(15)
)

print("\nUnique invalid store IDs:")
print(invalid_stores["store_id"].unique())


# ==========================================
# CHECK WHITESPACE IN IDS
# ==========================================

print("\n===== WHITESPACE CHECK =====")

print(
    "Products with leading/trailing spaces:",
    (clean_products["product_id"] !=
     clean_products["product_id"].str.strip()).sum()
)

print(
    "Sales product IDs with spaces:",
    (clean_sales["product_id"] !=
     clean_sales["product_id"].str.strip()).sum()
)

print(
    "Sales store IDs with spaces:",
    (clean_sales["store_id"] !=
     clean_sales["store_id"].str.strip()).sum()
)
print("Transactions with invalid product IDs:")
print(len(invalid_products))

print("\nTransactions with invalid store IDs:")
print(len(invalid_stores))

print("\nTransactions with BOTH invalid product and store IDs:")

both_invalid = clean_sales[
    (~clean_sales["product_id"].isin(clean_products["product_id"])) &
    (~clean_sales["store_id"].isin(clean_stores["store_id"]))
]

print(len(both_invalid))
print("Transaction with both invalid IDs:")
print(both_invalid)

print(both_invalid.to_string(index=False))
affected_transactions = pd.concat([
    invalid_products,
    invalid_stores
]).drop_duplicates(subset=["transaction_id"])

print("Total unique affected transactions:", len(affected_transactions))
# Combine invalid transactions
affected_transactions = pd.concat([
    invalid_products,
    invalid_stores
]).drop_duplicates(subset=["transaction_id"])

# Save them separately
affected_transactions.to_csv(
    "cleaned_data/invalid_transactions.csv",
    index=False
)

print("Invalid transactions saved successfully!")
# Investigate missing discounts
missing_discount = clean_sales[
    clean_sales["discount"].isna()
]

print("Missing discount records:", len(missing_discount))

print("\nReturned status:")
print(missing_discount["returned"].value_counts())

print("\nQuantity statistics:")
print(missing_discount["quantity"].describe())

print("\nSample missing discount records:")
print(missing_discount.head(10))
# Create an indicator for missing discounts
clean_sales["discount_missing"] = clean_sales["discount"].isna()

print("Missing discount indicator:")
print(clean_sales["discount_missing"].value_counts())

print("\nMissing discount count:")
print(clean_sales["discount"].isna().sum())
missing_customer = clean_sales[
    clean_sales["customer_id"].isna()
]

print("Missing customer IDs:", len(missing_customer))

print("\nReturned status:")
print(missing_customer["returned"].value_counts())

print("\nQuantity statistics:")
print(missing_customer["quantity"].describe())

print("\nSample records:")
print(missing_customer.head(10))
clean_sales["customer_missing"] = clean_sales["customer_id"].isna()

print("\nMissing customer indicator:")
print(clean_sales["customer_missing"].value_counts())
missing_emails = clean_customers[
    clean_customers["email"].isna()
]

print("Missing emails:", len(missing_emails))

print("\nCustomer age statistics:")
print(missing_emails["age"].describe())

print("\nGender distribution:")
print(missing_emails["gender"].value_counts())

print("\nSample records:")
print(missing_emails.head(10))
clean_customers["email_missing"] = clean_customers["email"].isna()

print("\nMissing email indicator:")
print(clean_customers["email_missing"].value_counts())
import os

os.makedirs("cleaned_data", exist_ok=True)

clean_customers.to_csv(
    "cleaned_data/clean_customers.csv", index=False
)

clean_products.to_csv(
    "cleaned_data/clean_products.csv", index=False
)

clean_sales.to_csv(
    "cleaned_data/clean_sales.csv", index=False
)

clean_stores.to_csv(
    "cleaned_data/clean_stores.csv", index=False
)

print("\nAll cleaned datasets saved successfully!")
import os

os.makedirs("cleaned_data", exist_ok=True)

clean_customers.to_csv("cleaned_data/clean_customers.csv", index=False)
clean_products.to_csv("cleaned_data/clean_products.csv", index=False)
clean_sales.to_csv("cleaned_data/clean_sales.csv", index=False)
clean_stores.to_csv("cleaned_data/clean_stores.csv", index=False)

print("\nAll cleaned datasets saved successfully!")
print("\n===== FINAL FILE VERIFICATION =====")

files = {
    "Customers": "cleaned_data/clean_customers.csv",
    "Products": "cleaned_data/clean_products.csv",
    "Sales": "cleaned_data/clean_sales.csv",
    "Stores": "cleaned_data/clean_stores.csv"
}

for name, path in files.items():
    df = pd.read_csv(path)
    print(f"{name}: {df.shape[0]} rows, {df.shape[1]} columns")