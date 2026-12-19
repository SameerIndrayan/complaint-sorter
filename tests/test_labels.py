import pandas as pd
import pytest

from complaint_sorter.labels import CLASSES, DISPLAY, PRODUCT_MAP, add_labels, map_product

# hand written table: raw product, sub-product, expected class
CASES = [
    ("Credit reporting", None, "credit_reporting"),
    ("Credit reporting, credit repair services, or other personal consumer reports", "Credit reporting", "credit_reporting"),
    ("Credit reporting, credit repair services, or other personal consumer reports", "Credit repair services", None),
    ("Credit reporting or other personal consumer reports", "Credit reporting", "credit_reporting"),
    ("Debt collection", "Medical debt", "debt_collection"),
    ("Credit card", None, "credit_card"),
    ("Credit card or prepaid card", "General-purpose credit card or charge card", "credit_card"),
    ("Credit card or prepaid card", "Store credit card", "credit_card"),
    ("Credit card or prepaid card", "General-purpose prepaid card", "prepaid_card"),
    ("Credit card or prepaid card", "Government benefit card", "prepaid_card"),
    ("Credit card or prepaid card", "Gift card", "prepaid_card"),
    ("Prepaid card", "Payroll card", "prepaid_card"),
    ("Bank account or service", "Checking account", "checking_savings"),
    ("Checking or savings account", "Savings account", "checking_savings"),
    ("Mortgage", "FHA mortgage", "mortgage"),
    ("Student loan", "Federal student loan servicing", "student_loan"),
    ("Vehicle loan or lease", "Lease", "vehicle_loan"),
    ("Consumer Loan", "Vehicle loan", "vehicle_loan"),
    ("Consumer Loan", "Vehicle lease", "vehicle_loan"),
    ("Consumer Loan", "Installment loan", "personal_loan"),
    ("Consumer Loan", "Title loan", "personal_loan"),
    ("Payday loan", None, "personal_loan"),
    ("Payday loan, title loan, or personal loan", "Payday loan", "personal_loan"),
    ("Payday loan, title loan, personal loan, or advance loan", "Earned wage access", "personal_loan"),
    ("Money transfers", "International money transfer", "money_transfer"),
    ("Virtual currency", None, "money_transfer"),
    ("Money transfer, virtual currency, or money service", "Virtual currency", "money_transfer"),
    ("Other financial service", "Check cashing", None),
    ("Debt or credit management", "Credit repair services", None),
]


@pytest.mark.parametrize("product,sub,expected", CASES)
def test_map_product_matches_hand_table(product, sub, expected):
    assert map_product(product, sub) == expected


def test_every_raw_product_is_in_hand_table():
    # catches a new name added to the map without a hand checked case
    assert {c[0] for c in CASES} == set(PRODUCT_MAP)


def test_all_targets_are_known_classes():
    targets = {v for v in PRODUCT_MAP.values() if v is not None} | {"prepaid_card", "vehicle_loan"}
    assert targets == set(CLASSES)
    assert set(DISPLAY) == set(CLASSES)


def test_unknown_product_raises():
    with pytest.raises(KeyError):
        map_product("Crypto lending", None)


def test_add_labels_drops_unmapped_rows():
    df = pd.DataFrame(
        {
            "product": ["Debt collection", "Other financial service", "Consumer Loan"],
            "sub_product": ["Other debt", "Check cashing", "Vehicle lease"],
        }
    )
    out = add_labels(df)
    assert out["product_class"].tolist() == ["debt_collection", "vehicle_loan"]


def test_nan_sub_product_is_treated_as_missing():
    # pandas gives nan, not none, for an empty sub-product cell
    assert map_product("Consumer Loan", float("nan")) == "personal_loan"
    assert map_product("Credit card or prepaid card", float("nan")) == "credit_card"
