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


# ---- issue, the second routing target ----

# credit report issues that consumers also file under other products, one queue per product for these
_REPORT = "credit_report"
_REPORT_ISSUES: dict[str, str | None] = {
    "Incorrect information on your report": _REPORT,
    "Improper use of your report": _REPORT,
    "Unable to get your credit report or credit score": _REPORT,
    "Problem with a credit reporting company's investigation into an existing problem": _REPORT,  # until aug 2023
    "Problem with a company's investigation into an existing problem": _REPORT,  # from aug 2023, same sub-issues
    "Credit monitoring or identity theft protection services": _REPORT,
    "Problem with fraud alerts or security freezes": _REPORT,
}

# product class -> raw cfpb issue name -> stable issue, none means an explicit drop
# covers every (class, issue) pair in the feb 2024 narrative export, 2015-03 to 2024-02
# old names are the pre april 2017 form, the 2023 names start on 2023-08-25
ISSUE_MAP: dict[str, dict[str, str | None]] = {
    "credit_reporting": {
        "Incorrect information on credit report": "incorrect_information",  # pre 2017
        "Incorrect information on your report": "incorrect_information",
        "Improper use of my credit report": "improper_use",  # pre 2017
        "Improper use of your report": "improper_use",
        "Credit reporting company's investigation": "investigation",  # pre 2017
        "Problem with a credit reporting company's investigation into an existing problem": "investigation",  # 2017 to aug 2023
        "Problem with a company's investigation into an existing problem": "investigation",  # from aug 2023
        "Problem with a company's investigation into an existing issue": "investigation",  # rarer 2017 variant, same sub-issues
        "Unable to get credit report/credit score": "unable_to_get_report",  # pre 2017
        "Unable to get your credit report or credit score": "unable_to_get_report",
        "Credit monitoring or identity protection": "monitoring_identity_theft",  # pre 2017, also held some fraud alert rows
        "Credit monitoring or identity theft protection services": "monitoring_identity_theft",
        "Identity theft protection or other monitoring services": "monitoring_identity_theft",
        "Problem with fraud alerts or security freezes": "fraud_alerts_freezes",  # own issue since 2017
        "Advertising and marketing, including promotional offers": None,  # strays from other products, 1 to 7 rows each
        "Closing on a mortgage": None,
        "Closing your account": None,
        "Dealing with your lender or servicer": None,
        "Getting a credit card": None,
        "Getting a line of credit": None,
        "Getting a loan": None,
        "Getting a loan or lease": None,
        "Getting the loan": None,
        "Other features, terms, or problems": None,
        "Problem when making payments": None,
        "Problem with a purchase shown on your statement": None,
        "Problem with the payoff process at the end of the loan": None,
        "Problems at the end of the loan or lease": None,
        "Struggling to pay mortgage": None,
        "Struggling to pay your loan": None,
        "Trouble during payment process": None,
        "Trouble using your card": None,
    },
    "debt_collection": {
        "Cont'd attempts collect debt not owed": "debt_not_owed",  # pre 2017
        "Attempts to collect debt not owed": "debt_not_owed",
        "Communication tactics": "communication_tactics",
        "Electronic communications": "communication_tactics",  # split off in aug 2023, same sub-issues as texts and emails
        "False statements or representation": "false_statements",
        "Disclosure verification of debt": "written_notification",  # pre 2017
        "Written notification about debt": "written_notification",
        "Taking/threatening an illegal action": "threatened_action",  # pre 2017
        "Took or threatened to take negative or legal action": "threatened_action",
        "Improper contact or sharing of info": "improper_contact",  # pre 2017
        "Threatened to contact someone or share information improperly": "improper_contact",
    },
    "credit_card": {
        **_REPORT_ISSUES,
        "Advertising and marketing": "advertising",  # pre 2017
        "Advertising and marketing, including promotional offers": "advertising",
        "Closing/Cancelling account": "closing_account",  # pre 2017
        "Closing your account": "closing_account",
        "APR or interest rate": "fees_interest",  # pre 2017 rows below became sub-issues of fees or interest
        "Balance transfer fee": "fees_interest",
        "Cash advance fee": "fees_interest",
        "Late fee": "fees_interest",
        "Other fee": "fees_interest",
        "Overlimit fee": "fees_interest",
        "Fees or interest": "fees_interest",
        "Application processing delay": "getting_card",  # now sub-issue delay in processing application
        "Credit determination": "getting_card",  # now sub-issue application denied
        "Unsolicited issuance of credit card": "getting_card",  # now sub-issue sent card you never applied for
        "Getting a credit card": "getting_card",
        "Arbitration": "other_features",  # pre 2017 rows below became sub-issues of other features
        "Balance transfer": "other_features",
        "Cash advance": "other_features",
        "Convenience checks": "other_features",
        "Credit card protection / Debt protection": "other_features",  # now add-on products and services
        "Customer service / Customer relations": "other_features",
        "Other": "other_features",
        "Privacy": "other_features",
        "Rewards": "other_features",
        "Other features, terms, or problems": "other_features",
        "Billing statement": "making_payments",  # closest new sub-issue is never received your bill
        "Payoff process": "making_payments",
        "Problem when making payments": "making_payments",
        "Billing disputes": "purchase_dispute",  # pre 2017
        "Problem with a purchase shown on your statement": "purchase_dispute",
        "Bankruptcy": "struggling_to_pay",  # now sub-issue filed for bankruptcy
        "Delinquent account": "struggling_to_pay",
        "Forbearance / Workout plans": "struggling_to_pay",
        "Struggling to pay your bill": "struggling_to_pay",
        "Credit line increase/decrease": "trouble_using_card",  # now sub-issue won't change your credit limit
        "Sale of account": "trouble_using_card",  # now sub-issue account sold or transferred
        "Trouble using your card": "trouble_using_card",
        "Identity theft / Fraud / Embezzlement": None,  # pre 2017, splits into fraud opened card and unauthorized charge
        "Transaction issue": None,  # pre 2017, splits into purchase disputes and card not working
    },
    "prepaid_card": {
        "Advertising, marketing or disclosures": "advertising",  # pre 2017
        "Advertising": "advertising",
        "Managing, opening, or closing account": "getting_closing_card",  # pre 2017
        "Problem getting a card or closing an account": "getting_closing_card",
        "Fraud or scam": "purchase_transfer",  # pre 2017, now charged for a purchase you did not make
        "Unauthorized transactions/trans. issues": "purchase_transfer",  # pre 2017
        "Problem with a purchase or transfer": "purchase_transfer",
        "Adding money": "trouble_using_card",  # pre 2017, now sub-issue problem adding money
        "Trouble using the card": "trouble_using_card",
        "Fees": "fees",  # pre 2017
        "Unexpected or other fees": "fees",
        "Overdraft, savings or rewards features": "overdraft",  # pre 2017
        "Problem with an overdraft": "overdraft",  # rare spelling
        "Problem with overdraft": "overdraft",
    },
    "checking_savings": {
        **_REPORT_ISSUES,
        "Opening an account": "opening_account",
        "Closing an account": "closing_account",
        "Deposits and withdrawals": "managing_account",  # pre 2017, now a sub-issue of managing an account
        "Using a debit or ATM card": "managing_account",  # pre 2017, now problem using a debit or atm card
        "Making/receiving payments, sending money": "managing_account",  # pre 2017, now problem making or receiving payments
        "Managing an account": "managing_account",
        "Problems caused by my funds being low": "funds_low",  # pre 2017
        "Problem caused by your funds being low": "funds_low",
        "Problem with a lender or other company charging your account": "company_charging_account",
        "Account opening, closing, or management": None,  # pre 2017, one name covers three new issues
        "Getting a line of credit": None,  # 1 stray row
    },
    "mortgage": {
        **_REPORT_ISSUES,
        "Application, originator, mortgage broker": "applying",  # pre 2017
        "Credit decision / Underwriting": "applying",  # pre 2017
        "Applying for a mortgage or refinancing an existing mortgage": "applying",
        "Settlement process and costs": "closing",  # pre 2017
        "Closing on a mortgage": "closing",
        "Loan servicing, payments, escrow account": "payment_process",  # pre 2017
        "Trouble during payment process": "payment_process",
        "Loan modification,collection,foreclosure": "struggling_to_pay",  # pre 2017
        "Struggling to pay mortgage": "struggling_to_pay",
    },
    "student_loan": {
        **_REPORT_ISSUES,
        "Dealing with my lender or servicer": "dealing_with_servicer",  # pre 2017
        "Dealing with your lender or servicer": "dealing_with_servicer",
        "Issue where my lender is my school": "dealing_with_servicer",  # new in aug 2023, the school is the servicer
        "Can't repay my loan": "struggling_to_repay",  # pre 2017
        "Struggling to repay your loan": "struggling_to_repay",
        "Getting a loan": "getting_loan",
        "Issue with income share agreement": None,  # new in aug 2023, 7 rows, not a loan
    },
    "vehicle_loan": {
        **_REPORT_ISSUES,
        "Shopping for a loan or lease": "getting_loan",  # pre 2017
        "Taking out the loan or lease": "getting_loan",  # pre 2017
        "Getting a loan or lease": "getting_loan",
        "Managing the loan or lease": "managing_loan",
        "Problems at the end of the loan or lease": "end_of_loan",
        "Problems when you are unable to pay": "struggling_to_pay",  # pre 2017
        "Struggling to pay your loan": "struggling_to_pay",
        "Repossession": "struggling_to_pay",  # aug 2023, took the repossession sub-issues out of struggling to pay
    },
    "personal_loan": {
        **_REPORT_ISSUES,
        "Shopping for a loan or lease": "getting_loan",  # pre 2017
        "Shopping for a line of credit": "getting_loan",  # pre 2017
        "Taking out the loan or lease": "getting_loan",  # pre 2017
        "Getting the loan": "getting_loan",
        "Getting a line of credit": "getting_loan",
        "Applied for loan/did not receive money": "loan_not_received",  # pre 2017
        "Was approved for a loan, but didn't receive money": "loan_not_received",  # two spellings since 2017
        "Was approved for a loan, but didn't receive the money": "loan_not_received",
        "Problems receiving the advance": "loan_not_received",  # aug 2023, earned wage access
        "Charged fees or interest I didn't expect": "unexpected_fees",  # pre 2017
        "Charged fees or interest you didn't expect": "unexpected_fees",
        "Unexpected fees": "unexpected_fees",  # aug 2023, earned wage access
        "Payment to acct not credited": "making_payments",  # pre 2017
        "Loan payment wasn't credited to your account": "making_payments",
        "Problem when making payments": "making_payments",
        "Issues with repayment": "making_payments",  # aug 2023, earned wage access
        "Can't stop charges to bank account": "bank_account_debits",  # pre 2017
        "Can't stop withdrawals from your bank account": "bank_account_debits",
        "Charged bank acct wrong day or amt": "bank_account_debits",  # pre 2017
        "Money was taken from your bank account on the wrong day or for the wrong amount": "bank_account_debits",
        "Can't contact lender": "cant_contact_lender",  # pre 2017
        "Can't contact lender or servicer": "cant_contact_lender",
        "Problems when you are unable to pay": "struggling_to_pay",  # pre 2017
        "Struggling to pay your loan": "struggling_to_pay",
        "Problem with the payoff process at the end of the loan": "payoff",
        "Received a loan I didn't apply for": "loan_not_applied_for",  # pre 2017
        "Received a loan you didn't apply for": "loan_not_applied_for",
        "Problem with additional add-on products or services": "add_on_products",
        "Credit limit changed": "line_of_credit",
        "Problem with cash advance": "line_of_credit",
        "Lender repossessed or sold the vehicle": "collateral",  # pre 2017, title loans
        "Lender damaged or destroyed vehicle": "collateral",  # pre 2017
        "Lender sold the property": "collateral",  # pre 2017
        "Lender damaged or destroyed property": "collateral",  # pre 2017
        "Vehicle was repossessed or sold the vehicle": "collateral",
        "Vehicle was damaged or destroyed the vehicle": "collateral",
        "Property was sold": "collateral",
        "Property was damaged or destroyed property": "collateral",
        "Confusing or misleading advertising or marketing": "advertising_disclosures",  # aug 2023
        "Confusing or missing disclosures": "advertising_disclosures",  # aug 2023
        "Managing the loan or lease": None,  # pre 2017, spread over several new issues
        "Managing the line of credit": None,  # pre 2017, same
        "Account terms and changes": None,  # pre 2017, 17 rows, no clear new issue
    },
    "money_transfer": {
        "Fraud or scam": "fraud_scam",
        "Incorrect/missing disclosures or info": "disclosures_advertising",  # pre 2017
        "Confusing or missing disclosures": "disclosures_advertising",
        "Confusing or misleading advertising or marketing": "disclosures_advertising",
        "Money was not available when promised": "funds_not_available",
        "Wrong amount charged or received": "wrong_amount",
        "Incorrect exchange rate": "wrong_amount",
        "Unauthorized transactions or other transaction problem": "unauthorized_transaction",
        "Other transaction issues": "other_transaction",  # pre 2017
        "Other transaction problem": "other_transaction",
        "Other service issues": "other_service",  # pre 2017
        "Other service problem": "other_service",
        "Problem with customer service": "other_service",
        "Managing, opening, or closing your mobile wallet account": "mobile_wallet",
        "Trouble accessing funds in your mobile or digital wallet": "mobile_wallet",  # aug 2023, took over from the line above
        "Overdraft, savings, or rewards features": "mobile_wallet",  # 61 rows, wallet and stored value features
        "Problem adding money": "mobile_wallet",
        "Unexpected or other fees": "fees",
        "Lost or stolen check": "lost_stolen",
        "Lost or stolen money order": "lost_stolen",
    },
}

# stable issues per product class, sorted so they line up run to run
ISSUE_CLASSES: dict[str, list[str]] = {
    cls: sorted({v for v in m.values() if v is not None}) for cls, m in ISSUE_MAP.items()
}


def map_issue(product_class: str, issue: str) -> str | None:
    """return the stable issue for a raw issue name inside a product class, or none to drop it"""
    if product_class not in ISSUE_MAP:
        raise KeyError(f"unknown product class: {product_class!r}")
    table = ISSUE_MAP[product_class]
    if issue not in table:
        raise KeyError(f"unknown cfpb issue for {product_class}: {issue!r}")
    return table[issue]


def add_issue_labels(df: pd.DataFrame) -> pd.DataFrame:
    """add an issue_class column next to product_class, dropped issues stay as none so product rows are kept"""
    out = df.copy()
    out["issue_class"] = [map_issue(c, i) for c, i in zip(out["product_class"], out["issue"])]
    return out
