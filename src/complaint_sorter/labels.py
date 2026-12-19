"""map raw cfpb product names onto a stable set of classes across taxonomy changes"""

from __future__ import annotations

import pandas as pd

# stable class ids in a fixed order so confusion matrices always line up
CLASSES = [
    "credit_reporting",
    "debt_collection",
    "credit_card",
    "prepaid_card",
    "checking_savings",
    "mortgage",
    "student_loan",
    "vehicle_loan",
    "personal_loan",
    "money_transfer",
]

# names shown in the report and the app
DISPLAY = {
    "credit_reporting": "Credit reporting",
    "debt_collection": "Debt collection",
    "credit_card": "Credit card",
    "prepaid_card": "Prepaid card",
    "checking_savings": "Checking or savings account",
    "mortgage": "Mortgage",
    "student_loan": "Student loan",
    "vehicle_loan": "Vehicle loan or lease",
    "personal_loan": "Payday, title or personal loan",
    "money_transfer": "Money transfer or virtual currency",
}

# every raw product name seen in the narrative era (2015-03 to 2024-02)
# none means the product is dropped because it is tiny or not a routing queue
PRODUCT_MAP: dict[str, str | None] = {
    "Credit reporting": "credit_reporting",  # pre april 2017 name
    "Credit reporting, credit repair services, or other personal consumer reports": "credit_reporting",  # 2017 to 2022
    "Credit reporting or other personal consumer reports": "credit_reporting",  # 2022 onward
    "Debt collection": "debt_collection",
    "Credit card": "credit_card",  # used both before 2017 and again after the 2022 split
    "Credit card or prepaid card": "credit_card",  # 2017 to 2022, prepaid rows are split out by sub-product
    "Prepaid card": "prepaid_card",
    "Bank account or service": "checking_savings",  # pre 2017 name
    "Checking or savings account": "checking_savings",
    "Mortgage": "mortgage",
    "Student loan": "student_loan",
    "Vehicle loan or lease": "vehicle_loan",
    "Consumer Loan": "personal_loan",  # pre 2017, vehicle rows are split out by sub-product
    "Payday loan": "personal_loan",
    "Payday loan, title loan, or personal loan": "personal_loan",
    "Payday loan, title loan, personal loan, or advance loan": "personal_loan",
    "Money transfers": "money_transfer",
    "Virtual currency": "money_transfer",
    "Money transfer, virtual currency, or money service": "money_transfer",
    "Other financial service": None,  # a few hundred rows with no clear queue
    "Debt or credit management": None,  # new in 2023 and too small to learn
}

RAW_PRODUCTS = list(PRODUCT_MAP)

# prepaid sub-products that lived under the combined card product from 2017 to 2022
_PREPAID_SUBS = {"gift card", "payroll card", "government benefit card", "student prepaid card"}


def map_product(product: str, sub_product: str | None = None) -> str | None:
    """return the stable class for one raw product and sub-product, or none to drop it"""
    if product not in PRODUCT_MAP:
        raise KeyError(f"unknown cfpb product: {product!r}")
    cls = PRODUCT_MAP[product]
    sub = sub_product.strip().lower() if isinstance(sub_product, str) else ""  # missing comes as none or nan
    if product == "Credit card or prepaid card" and ("prepaid" in sub or sub in _PREPAID_SUBS):
        return "prepaid_card"  # prepaid rows go to their own class
    if product == "Consumer Loan" and sub.startswith("vehicle"):
        return "vehicle_loan"  # old consumer loan held car loans and leases too
    if product.startswith("Credit reporting, credit repair") and sub == "credit repair services":
        return None  # credit repair moved to debt or credit management which we drop
    return cls


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """add a product_class column and drop rows whose product has no class"""
    out = df.copy()
    out["product_class"] = [
        map_product(p, s) for p, s in zip(out["product"], out["sub_product"])
    ]
    return out[out["product_class"].notna()].reset_index(drop=True)
