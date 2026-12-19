import pandas as pd
import pytest

from complaint_sorter.labels import (
    CLASSES, DISPLAY, ISSUE_CLASSES, ISSUE_MAP, PRODUCT_MAP, add_issue_labels, add_labels, map_issue, map_product,
)
from complaint_sorter.run import load_extract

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


# hand written table of renamed issue pairs: product class, old name, new name, stable issue
# old names are the pre april 2017 cfpb form unless the comment says 2023
RENAMED_ISSUES = [
    ("debt_collection", "Cont'd attempts collect debt not owed", "Attempts to collect debt not owed", "debt_not_owed"),
    ("debt_collection", "Disclosure verification of debt", "Written notification about debt", "written_notification"),
    ("debt_collection", "Taking/threatening an illegal action", "Took or threatened to take negative or legal action", "threatened_action"),
    ("debt_collection", "Improper contact or sharing of info", "Threatened to contact someone or share information improperly", "improper_contact"),
    ("debt_collection", "Communication tactics", "Electronic communications", "communication_tactics"),  # 2023 split
    ("credit_reporting", "Incorrect information on credit report", "Incorrect information on your report", "incorrect_information"),
    ("credit_reporting", "Improper use of my credit report", "Improper use of your report", "improper_use"),
    ("credit_reporting", "Credit reporting company's investigation",
     "Problem with a credit reporting company's investigation into an existing problem", "investigation"),
    ("credit_reporting", "Problem with a credit reporting company's investigation into an existing problem",
     "Problem with a company's investigation into an existing problem", "investigation"),  # 2023 rename
    ("credit_reporting", "Unable to get credit report/credit score", "Unable to get your credit report or credit score", "unable_to_get_report"),
    ("credit_reporting", "Credit monitoring or identity protection", "Credit monitoring or identity theft protection services", "monitoring_identity_theft"),
    ("credit_card", "Problem with a credit reporting company's investigation into an existing problem",
     "Problem with a company's investigation into an existing problem", "credit_report"),  # 2023 rename
    ("credit_card", "Closing/Cancelling account", "Closing your account", "closing_account"),
    ("credit_card", "Advertising and marketing", "Advertising and marketing, including promotional offers", "advertising"),
    ("credit_card", "Billing disputes", "Problem with a purchase shown on your statement", "purchase_dispute"),
    ("credit_card", "Late fee", "Fees or interest", "fees_interest"),
    ("credit_card", "Unsolicited issuance of credit card", "Getting a credit card", "getting_card"),
    ("credit_card", "Forbearance / Workout plans", "Struggling to pay your bill", "struggling_to_pay"),
    ("credit_card", "Credit line increase/decrease", "Trouble using your card", "trouble_using_card"),
    ("prepaid_card", "Managing, opening, or closing account", "Problem getting a card or closing an account", "getting_closing_card"),
    ("prepaid_card", "Unauthorized transactions/trans. issues", "Problem with a purchase or transfer", "purchase_transfer"),
    ("prepaid_card", "Fees", "Unexpected or other fees", "fees"),
    ("prepaid_card", "Overdraft, savings or rewards features", "Problem with overdraft", "overdraft"),
    ("checking_savings", "Problems caused by my funds being low", "Problem caused by your funds being low", "funds_low"),
    ("checking_savings", "Deposits and withdrawals", "Managing an account", "managing_account"),
    ("checking_savings", "Using a debit or ATM card", "Managing an account", "managing_account"),
    ("mortgage", "Application, originator, mortgage broker", "Applying for a mortgage or refinancing an existing mortgage", "applying"),
    ("mortgage", "Settlement process and costs", "Closing on a mortgage", "closing"),
    ("mortgage", "Loan servicing, payments, escrow account", "Trouble during payment process", "payment_process"),
    ("mortgage", "Loan modification,collection,foreclosure", "Struggling to pay mortgage", "struggling_to_pay"),
    ("student_loan", "Dealing with my lender or servicer", "Dealing with your lender or servicer", "dealing_with_servicer"),
    ("student_loan", "Can't repay my loan", "Struggling to repay your loan", "struggling_to_repay"),
    ("vehicle_loan", "Taking out the loan or lease", "Getting a loan or lease", "getting_loan"),
    ("vehicle_loan", "Problems when you are unable to pay", "Struggling to pay your loan", "struggling_to_pay"),
    ("vehicle_loan", "Struggling to pay your loan", "Repossession", "struggling_to_pay"),  # 2023 split
    ("personal_loan", "Can't contact lender", "Can't contact lender or servicer", "cant_contact_lender"),
    ("personal_loan", "Charged fees or interest I didn't expect", "Charged fees or interest you didn't expect", "unexpected_fees"),
    ("personal_loan", "Received a loan I didn't apply for", "Received a loan you didn't apply for", "loan_not_applied_for"),
    ("personal_loan", "Payment to acct not credited", "Loan payment wasn't credited to your account", "making_payments"),
    ("personal_loan", "Can't stop charges to bank account", "Can't stop withdrawals from your bank account", "bank_account_debits"),
    ("personal_loan", "Charged bank acct wrong day or amt",
     "Money was taken from your bank account on the wrong day or for the wrong amount", "bank_account_debits"),
    ("personal_loan", "Applied for loan/did not receive money", "Was approved for a loan, but didn't receive the money", "loan_not_received"),
    ("personal_loan", "Was approved for a loan, but didn't receive money",
     "Was approved for a loan, but didn't receive the money", "loan_not_received"),  # two spellings at once
    ("personal_loan", "Lender repossessed or sold the vehicle", "Vehicle was repossessed or sold the vehicle", "collateral"),
    ("money_transfer", "Other transaction issues", "Other transaction problem", "other_transaction"),
    ("money_transfer", "Other service issues", "Other service problem", "other_service"),
    ("money_transfer", "Incorrect/missing disclosures or info", "Confusing or missing disclosures", "disclosures_advertising"),
    ("money_transfer", "Managing, opening, or closing your mobile wallet account",
     "Trouble accessing funds in your mobile or digital wallet", "mobile_wallet"),  # 2023
]

# hand written explicit drops: product class, raw issue
DROPPED_ISSUES = [
    ("checking_savings", "Account opening, closing, or management"),  # one old name, three new issues
    ("credit_card", "Identity theft / Fraud / Embezzlement"),
    ("credit_card", "Transaction issue"),
    ("personal_loan", "Managing the loan or lease"),
    ("student_loan", "Issue with income share agreement"),
    ("credit_reporting", "Struggling to pay mortgage"),  # stray from another product
]


@pytest.mark.parametrize("cls,old,new,expected", RENAMED_ISSUES)
def test_renamed_issue_pairs_land_on_the_same_stable_issue(cls, old, new, expected):
    assert map_issue(cls, old) == expected
    assert map_issue(cls, new) == expected


@pytest.mark.parametrize("cls,issue", DROPPED_ISSUES)
def test_explicit_issue_drops(cls, issue):
    assert issue in ISSUE_MAP[cls]  # a drop is a written entry, not a missing one
    assert map_issue(cls, issue) is None


def test_issue_table_covers_every_product_class():
    assert set(ISSUE_MAP) == set(CLASSES) == set(ISSUE_CLASSES)
    for cls, issues in ISSUE_CLASSES.items():
        assert len(issues) >= 4, cls  # each queue splits into a few issues


def test_same_issue_name_can_mean_different_things_per_product():
    # credit report issues filed under another product go to one credit_report queue for that product
    assert map_issue("credit_reporting", "Incorrect information on your report") == "incorrect_information"
    assert map_issue("mortgage", "Incorrect information on your report") == "credit_report"
    # fraud or scam is a purchase problem on a prepaid card but its own issue for money transfers
    assert map_issue("prepaid_card", "Fraud or scam") == "purchase_transfer"
    assert map_issue("money_transfer", "Fraud or scam") == "fraud_scam"


def test_unknown_issue_raises():
    with pytest.raises(KeyError):
        map_issue("debt_collection", "Crypto rug pull")
    with pytest.raises(KeyError):
        map_issue("crypto", "Fraud or scam")


def test_every_issue_name_in_the_extract_maps():
    df = add_issue_labels(load_extract())
    pairs = set(zip(df["product_class"], df["issue"]))
    assert all(i in ISSUE_MAP[c] for c, i in pairs)  # no name falls through
    assert df["issue_class"].notna().all()  # no extract row hits a drop
    for cls, part in df.groupby("product_class"):
        assert set(part["issue_class"]) <= set(ISSUE_CLASSES[cls])


def test_add_issue_labels_keeps_rows_with_a_dropped_issue():
    df = pd.DataFrame({"product_class": ["debt_collection", "credit_card"],
                       "issue": ["Cont'd attempts collect debt not owed", "Transaction issue"]})
    out = add_issue_labels(df)
    assert len(out) == 2  # the product label is still good even when the issue is dropped
    assert out["issue_class"].tolist()[0] == "debt_not_owed"
    assert out["issue_class"].isna().tolist() == [False, True]
