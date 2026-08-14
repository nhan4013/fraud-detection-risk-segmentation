# Executive Summary: Fraud Detection & Customer Risk Segmentation

*Analysis of 1.85M simulated card transactions (Jan 2019 - Dec 2020), 999 customers.*

## Problem

Card fraud costs money in two ways: fraud that isn't caught fast enough, and marketing/risk
programs that treat every customer the same. This analysis builds (1) a model that scores each
transaction's fraud risk in real time, and (2) customer segments so risk and marketing teams can
act differently on different customer groups instead of a one-size-fits-all policy.

## Key Findings

- **Fraud is rare but not random.** Only 0.52% of transactions are fraudulent, but they cluster
  hard around a few signals:
  - **Time of day**: fraud rate is ~20x higher overnight (10pm-3am) than during the day.
  - **Spending speed**: a customer with 3+ purchases in the last hour is ~23x more likely to be
    committing fraud than one with none.
  - **Amount**: fraudulent purchases average $531 vs. $68 for normal ones overall - and per
    customer, a fraudulent charge runs about 7x above what that same customer normally spends,
    a stronger and more personalized signal than the raw dollar amount alone.
- **A tuned model catches the large majority of fraud.** Testing on 5 months of held-out data
  (Aug-Dec 2020, never seen during training), the model correctly flags **90% of fraudulent
  transactions**, worth **96.8% of the total dollar value of fraud** in that period. The
  trade-off: to catch that much fraud, roughly 6 in 10 flagged transactions turn out to be
  legitimate customers who'd face extra checks (step-up authentication or manual review).
- **Customers split into 4 actionable groups**, not one:
  - **Top Spenders** (153 customers) - heaviest, most frequent spenders, essentially zero fraud.
  - **High-Value Regulars** (337) - strong, consistent spenders, essentially zero fraud.
  - **Core Customers** (418) - the everyday majority, very low fraud (~1%).
  - **High-Risk / Compromised Accounts** (91) - low activity, unusually large purchases, and
    **every single transaction on these accounts is fraudulent**. These are almost certainly
    compromised cards, not normal customers.

## Recommended Actions

1. **Deploy the model to flag transactions above the tuned risk threshold** for step-up
   authentication or manual review - it catches ~97% of fraud dollars while only reviewing a
   manageable slice of legitimate traffic.
2. **Investigate the 91 High-Risk accounts immediately** - reissue cards and add enhanced
   monitoring. These accounts show no legitimate activity at all.
3. **Stop marketing to everyone the same way**: upsell premium products to Top Spenders,
   run retention/cross-sell offers for High-Value Regulars, keep standard campaigns for Core
   Customers, and exclude the High-Risk segment from marketing entirely.

## Estimated Business Value

Over the 5-month test period alone, total fraud exposure was **$901,380**. Operating the model
at the recommended threshold would have caught **$872,903 of that (96.8%)**, while flagging
**$1.10M** in legitimate transactions for extra friction - a real operational cost, not a free
win, but a large net positive versus catching fraud today's way. Annualized, that's on the order
of **~$2.1M in fraud exposure caught per year** on this transaction volume.

*(Figures are from a simulated dataset used for methodology demonstration - the framework for
tracking real, realized business value is the deliverable, not the specific dollar amounts.)*
