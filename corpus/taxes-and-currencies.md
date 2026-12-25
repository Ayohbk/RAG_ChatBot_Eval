---
status: current
updated: 2026-07-11
---
# Taxes and currencies

## VAT

Orchard Ledger calculates VAT automatically for customers in the EU, based on the customer's country and whether they have a valid VAT ID. Standard rates are updated within 5 business days of an official rate change.

## Reverse charge

When you invoice a business customer in another EU country who has a valid VAT ID, the reverse charge mechanism is applied automatically. The invoice then shows 0% VAT with the required notice. VAT IDs are validated against the EU VIES service when you save the customer. If VIES is unavailable, the VAT ID is saved as "unverified" and reverse charge is not applied until it has been verified.

## Currencies

Invoices can be issued in 32 currencies. Exchange rates used in reports come from the European Central Bank daily reference rates. Each account has one base currency, which is set at sign-up.

## Sales tax outside the EU

US sales tax is not calculated automatically. You can add a manual tax rate to a line item.
