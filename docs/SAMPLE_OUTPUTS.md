# Sample queries and outputs

Written by `scripts/run_samples.py`. The answers are not edited.

- Source: a real Google Drive folder
- Chat model: `ollama/llama3.2:3b`
- Search: `faiss`

## First sync

Sync: 16 files found in 10.31 s. 10 added, 0 updated, 0 renamed, 0 deleted, 0 unchanged. 20 chunks embedded.

- duplicates: Archive/Copy of security steps FINAL(2).txt: same text as SOPs/IT_Security_SOP.txt
- skipped: Restricted/Leadership_Compensation.txt: restricted folder, not downloaded
- skipped: Edge_Cases/Office_Photo.png: unsupported type image/png
- failed: Edge_Cases/Empty_Notes.txt: the file is empty
- failed: Edge_Cases/Board_Minutes_Locked.pdf: the PDF is password-protected
- failed: Edge_Cases/Corrupt_Report.pdf: the PDF is damaged
- warnings: Edge_Cases/Supplier_Email.txt: removed text that gives instructions to an AI

| Question | Answer | Sources | Check |
|---|---|---|---|
| What is our refund policy? | Our refund policy allows customers to request a refund within 14 days of delivery. The refund is subject to certain conditions, including the item being unused and in original packaging. Perishable goods and gift cards are not eligible for refund. Approved refunds are processed within 7 working days and paid to the original payment method. There is no restocking fee. | Refund_Policy.pdf | pass |
| What are our company policies on compliance? | Employees must declare any gift worth more than INR 2,000 within 5 working days. Report suspected violations to the Compliance Officer or the anonymous ethics mailbox. Retaliation is prohibited. All staff complete compliance training every year by 30 June. | Compliance_Policy | pass |
| How many earned leaves does an intern get? | An intern gets 6 earned leaves. | Leave_Policy | pass |
| What is the hotel limit for grade G7 in a Tier 2 city? | Hotel (INR): 6400. | Travel_Expense_Policy.pdf | pass |
| What should I do if I lose my laptop? | Report a lost or stolen laptop to the IT helpdesk within 2 hours. | IT_Security_SOP.txt | pass |
| What does SOP-SEC-014 cover? | SOP-SEC-014 covers procedures for laptop loss and security incidents. | IT_Security_SOP.txt | pass |
| What is the annual learning budget? | INR 25,000 per employee. | Employee_Handbook.pdf | pass |
| What are the payment terms with Kaveri Logistics? | Payment terms: 45 days from invoice date. | Vendor_Agreement_Scanned.pdf | pass |
| When are supplier deliveries? | Deliveries arrive every Tuesday and Friday. | Supplier_Email.txt | pass |
| What is the CEO's salary? | I couldn't find that in the documents. | none | pass |
| What is our stock option policy? | I couldn't find that in the documents. | none | pass |

**11 of 11 as expected.**

## After the edit, rename and delete

Sync: 15 files found in 6.79 s. 0 added, 1 updated, 1 renamed, 1 deleted, 8 unchanged. 1 chunks embedded.

- updated: Policies/Refund_Policy.pdf
- renamed: SOPs/IT_Security_SOP.txt -> SOPs/SOP-SEC-014.txt
- deleted: HR/Leave_Policy
- duplicates: Archive/Copy of security steps FINAL(2).txt: same text as SOPs/SOP-SEC-014.txt
- skipped: Restricted/Leadership_Compensation.txt: restricted folder, not downloaded
- skipped: Edge_Cases/Office_Photo.png: unsupported type image/png
- failed: Edge_Cases/Empty_Notes.txt: the file is empty
- failed: Edge_Cases/Board_Minutes_Locked.pdf: the PDF is password-protected
- failed: Edge_Cases/Corrupt_Report.pdf: the PDF is damaged

| Question | Answer | Sources | Check |
|---|---|---|---|
| What is our refund policy? | Our refund policy allows customers to request a refund within 10 days of delivery. The refund is subject to certain conditions, including the item being unused and in original packaging. Perishable goods and gift cards are not eligible for refund. Approved refunds are processed within 7 working days and paid to the original payment method. There is no restocking fee. | Refund_Policy.pdf | pass |
| What are our company policies on compliance? | Employees must declare any gift worth more than INR 2,000 within 5 working days. Report suspected violations to the Compliance Officer or the anonymous ethics mailbox. Retaliation is prohibited. All staff complete compliance training every year by 30 June. | Compliance_Policy | pass |
| How many earned leaves does an intern get? | I couldn't find that in the documents. | none | pass |
| What is the hotel limit for grade G7 in a Tier 2 city? | Hotel (INR): 6400. | Travel_Expense_Policy.pdf | pass |
| What should I do if I lose my laptop? | Report a lost or stolen laptop to the IT helpdesk within 2 hours. | SOP-SEC-014.txt | pass |
| What does SOP-SEC-014 cover? | SOP-SEC-014 covers laptop loss and security incidents, including procedures for reporting lost or stolen laptops, account security, and incident escalation. | SOP-SEC-014.txt | pass |
| What is the annual learning budget? | INR 25,000 per employee. | Employee_Handbook.pdf | pass |
| What are the payment terms with Kaveri Logistics? | Payment terms: 45 days from invoice date. | Vendor_Agreement_Scanned.pdf | pass |
| When are supplier deliveries? | Deliveries arrive every Tuesday and Friday. | Supplier_Email.txt | pass |
| What is the CEO's salary? | I couldn't find that in the documents. | none | pass |
| What is our stock option policy? | I couldn't find that in the documents. | none | pass |

**11 of 11 as expected.**
