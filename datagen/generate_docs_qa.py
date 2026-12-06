"""Personal documents with questions, for training the document reader (phase 36).

    python -m datagen.generate_docs_qa --n 200000 --out data/docqa

Each line: {"passages": [[title, text], ...], "question": "...", "answer": "..." or null, "kind": doc type,
"field": field}. The answer is always copied word for word from a passage; null means "not in these passages".

What it teaches the reader:
- read the field asked about, not its look-alike ("bill date" vs "due date", rent vs deposit);
- pick the right document when two are given ("my electricity bill" with a rent agreement beside it);
- say "not here" (about one question in five) instead of guessing;
- English and Hinglish questions, many date and money formats.
Layouts (index % 4 == 3) and question phrasings (index % 8: 6 val, 7 test) are held out, so the grade measures
documents and questions the reader never saw.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

VERSION = "4"           # bump when the documents change: train_reader.bat writes them again

FIRST = ["Akash", "Priya", "Rohan", "Neha", "Arjun", "Ananya", "Vikram", "Meera", "Kabir", "Sara", "Ishaan", "Riya",
         "Aditya", "Kavya", "Siddharth", "Pooja", "Rahul", "Divya", "Karthik", "Sneha", "Manoj", "Lakshmi", "Farhan",
         "Zoya", "Joseph", "Maria", "Gurpreet", "Harpreet", "Venkat", "Anjali"]
LAST = ["Sharma", "Kumar", "Reddy", "Iyer", "Nair", "Patel", "Singh", "Gupta", "Rao", "Menon", "Das", "Khan",
        "Fernandes", "Joshi", "Mehta", "Pillai", "Banerjee", "Chopra", "Hegde", "Shetty"]
CITIES = ["Bengaluru", "Mumbai", "Pune", "Hyderabad", "Chennai", "Delhi", "Kolkata", "Mysuru", "Tumakuru", "Kochi",
          "Jaipur", "Ahmedabad", "Mangaluru", "Noida", "Gurugram", "Indore", "Lucknow", "Coimbatore"]
STREETS = ["MG Road", "Residency Road", "4th Cross, Indiranagar", "HSR Layout Sector 2", "Linking Road", "FC Road",
           "Banjara Hills Road No. 3", "Anna Salai", "Salt Lake Sector V", "Vijayanagar 2nd Stage", "Koramangala 5th Block"]
COMPANIES = ["Nimbus Labs", "Orbit Software", "Kaveri Systems", "Bluepeak Analytics", "Tara Fintech", "Lotus Digital",
             "Sahyadri Robotics", "Indus Cloud", "Vega Motors", "Banyan Health"]
ROLES = ["Software Engineer", "Data Analyst", "Product Designer", "ML Engineer", "Associate Consultant",
         "Backend Developer", "Research Intern", "Marketing Executive", "QA Engineer", "Site Reliability Engineer"]
MERCHANTS = ["Swiggy", "Zomato", "Amazon", "Flipkart", "Myntra", "BigBasket", "Croma", "Nykaa", "Zepto", "Ajio"]
ITEMS = ["wireless mouse", "running shoes", "paneer butter masala", "phone case", "LED desk lamp", "water bottle",
         "biryani combo", "USB-C cable", "cotton kurta", "notebook pack", "bluetooth speaker", "coffee beans"]
INSURERS = ["Suraksha General Insurance", "Lakshya Life", "Kavach Health Insurance", "Raksha Motor Insurance"]
AIRLINES = [("IndiGo", "6E"), ("Air India", "AI"), ("Akasa Air", "QP"), ("Vistara", "UK"), ("SpiceJet", "SG")]
TRAINS = ["Shatabdi Express", "Rajdhani Express", "Vande Bharat Express", "Udyan Express", "Chennai Mail"]
PRODUCTS = [("Samsung", "washing machine"), ("LG", "refrigerator"), ("Sony", "headphones"), ("Dell", "laptop"),
            ("Philips", "air fryer"), ("Bosch", "dishwasher"), ("boAt", "smartwatch"), ("Lenovo", "tablet")]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 < n % 100 < 14 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def date(rng) -> str:
    d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.choice([2024, 2025, 2026, 2027])
    return rng.choice([f"{d} {MONTHS[m - 1]} {y}", f"{d:02d}/{m:02d}/{y}", f"{MONTHS[m - 1]} {d}, {y}",
                       f"{ordinal(d)} {MONTHS[m - 1]} {y}", f"{d}-{MONTHS[m - 1][:3]}-{y}", f"{y}-{m:02d}-{d:02d}"])


def money(rng, lo: int, hi: int, step: int = 1) -> str:
    v = rng.randrange(lo, hi, step)
    s = f"{v:,}" if v >= 1000 else str(v)
    s = s.replace(",", "") if rng.random() < 0.15 else _indian(v) if rng.random() < 0.5 else s
    return rng.choice([f"Rs. {s}", f"Rs {s}", f"INR {s}", f"{s}/-", f"Rs. {s}.00", f"₹{s}"])


def _indian(v: int) -> str:
    s = str(v)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + parts) + "," + tail


def person(rng) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def code(rng, n: int, letters: bool = True) -> str:
    chars = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789" if letters else "0123456789"
    return "".join(rng.choice(chars) for _ in range(n))


FILLER = ["All terms are subject to the laws of India.", "Please keep this document for your records.",
          "This is a computer generated document and needs no signature.", "For queries, contact customer care.",
          "Any dispute shall be settled amicably between the parties.", "Taxes are applicable as per government rules.",
          "Thank you for choosing us.", "Both parties have read and agreed to the terms above.",
          "Terms and conditions apply.", "Kindly retain a copy for future reference."]


# ------------------------------------------------------------------ document types: fields, layouts, questions
# Each type: fields(rng) -> {field: value}, layouts: [template with {field}], questions: {field: [phrasings]}.
# A field missing from a layout (or set to None) makes its questions unanswerable for that document.
DOCS = {
    "rent agreement": {
        "titles": ["rent_agreement_{y}.pdf", "Rental Agreement - {city}.pdf", "lease_agreement.pdf"],
        "fields": lambda r: {"landlord": person(r), "tenant": person(r), "address": f"{r.randint(1, 240)}, {r.choice(STREETS)}, {r.choice(CITIES)}",
                             "rent": money(r, 8000, 60000, 500), "due": f"{ordinal(r.randint(1, 10))} of every month",
                             "deposit": money(r, 20000, 300000, 5000), "start": date(r), "duration": f"{r.choice([11, 12, 24, 36])} months",
                             "notice": r.choice(["one month", "two months", "30 days", "60 days", "three months"]),
                             "late_fee": money(r, 100, 2000, 50) if r.random() < 0.6 else None},
        "layouts": [
            "RENTAL AGREEMENT. This agreement is made on {start} between {landlord} (the Landlord) and {tenant} (the Tenant) "
            "for the premises at {address}. {f} The monthly rent of {rent} shall be paid on or before the {due}. The Tenant has "
            "paid a security deposit of {deposit}, refundable at the end of the tenancy. {late_clause}The agreement is valid for "
            "{duration}. Either party may terminate it by giving {notice} notice in writing. {f}",
            "LEASE DEED\nLandlord: {landlord}\nTenant: {tenant}\nProperty: {address}\nCommencement: {start}\nTerm: {duration}\n"
            "Monthly rent: {rent}, payable by the {due}\nSecurity deposit: {deposit}\nNotice period: {notice}\n{late_line}{f}",
            "This rent agreement between {landlord}, owner of the flat at {address}, and {tenant} begins on {start}. {f} "
            "Rent: {rent} per month, due on the {due}. Deposit: {deposit}. Lock-in and term: {duration}. Notice: {notice}. {late_clause}",
            "AGREEMENT OF TENANCY. Owner {landlord} lets the house at {address} to {tenant} from {start} for {duration}. "
            "The tenant shall pay {rent} every month before the {due} and has deposited {deposit}. {f} To vacate, "
            "{notice} notice is required. {late_clause}{f}"],
        "extra": {"late_clause": lambda v: f"A late fee of {v['late_fee']} applies to payments after the due date. " if v["late_fee"] else "",
                  "late_line": lambda v: f"Late payment fee: {v['late_fee']}\n" if v["late_fee"] else ""},
        "questions": {
            "rent": ["how much is my rent", "what is the monthly rent", "how much rent do I pay", "what's the rent amount in my agreement",
                     "rent kitna hai", "how much is the rent per month", "mera rent kitna hai", "what rent did we agree on",
                     "what's the rent in the lease", "monthly rent kitna hai"],
            "due": ["when is the rent due", "when do I have to pay rent", "what's the rent due date", "by when should rent be paid",
                    "rent kab tak dena hai", "on which date is rent due", "when is rent due according to my rent agreement",
                    "what day of the month is rent due", "rent kis date tak bharna hai", "till which date can I pay the rent"],
            "deposit": ["how much is the security deposit", "what did I pay as deposit", "what's the deposit amount",
                        "deposit kitna diya tha", "how much deposit is in my rent agreement", "how big is the security deposit",
                        "what is the refundable deposit", "security deposit kitna hai"],
            "notice": ["what is the notice period", "how much notice do I need to give", "notice period kitna hai",
                       "how long is the notice period in my rent agreement", "how early must I tell the landlord before leaving",
                       "what's the notice period to vacate", "kitne din pehle batana hai", "how much notice to end the lease"],
            "landlord": ["who is the landlord", "what's my landlord's name", "who owns the flat", "landlord ka naam kya hai",
                         "who is the owner in the rent agreement", "whose name is on the agreement as landlord"],
            "start": ["when does the agreement start", "what's the start date of my lease", "from when is the agreement valid",
                      "agreement kab se shuru hai", "when did the tenancy begin", "what is the commencement date"],
            "duration": ["how long is the agreement", "what's the term of my lease", "for how many months is the agreement",
                         "agreement kitne mahine ka hai", "how long is the tenancy", "what's the lease duration"],
            "late_fee": ["what is the late fee", "how much is the late payment fee", "late fee kitni hai",
                         "what happens if I pay rent late", "is there a penalty for late rent", "how much is the fine for late payment"],
            "address": ["what's the address of the flat", "which property is the agreement for", "flat ka address kya hai",
                        "where is the rented house", "what address is on my rent agreement"]}},
    "electricity bill": {
        "titles": ["electricity_bill_{mon}.pdf", "BESCOM bill {mon} {y}.pdf", "power_bill.pdf"],
        "fields": lambda r: {"consumer": code(r, 10, False), "bill_date": date(r), "due_date": date(r),
                             "amount": money(r, 300, 6000, 10), "units": f"{r.randint(60, 900)} units",
                             "surcharge": money(r, 10, 150, 5) if r.random() < 0.5 else None, "name": person(r)},
        "layouts": [
            "ELECTRICITY BILL. Consumer name: {name}. Consumer number: {consumer}. Bill date: {bill_date}. Units consumed: {units}. "
            "Amount payable: {amount}. Due date: {due_date}. {sur_clause}{f}",
            "Electricity Supply Company\n{name}, consumer no {consumer}\nBilling date {bill_date}\nConsumption {units}\n"
            "Total due {amount}\nPay by {due_date}\n{sur_line}{f}",
            "Dear {name}, your power bill dated {bill_date} for {units} comes to {amount}. Please pay before {due_date} to "
            "avoid disconnection. {sur_clause}Consumer ID {consumer}. {f}",
            "BILL SUMMARY | Account {consumer} | Holder {name} | Issued {bill_date} | Energy used {units} | Net amount {amount} | "
            "Last date to pay {due_date} | {sur_clause}{f}"],
        "extra": {"sur_clause": lambda v: f"A late payment surcharge of {v['surcharge']} applies after the due date. " if v["surcharge"] else "",
                  "sur_line": lambda v: f"Late surcharge {v['surcharge']}\n" if v["surcharge"] else ""},
        "questions": {
            "amount": ["how much is my electricity bill", "what's the bill amount", "how much do I have to pay for electricity",
                       "bijli ka bill kitna hai", "what's the total due on the power bill", "how much is the current bill",
                       "electricity bill kitna aaya", "what is the amount payable"],
            "due_date": ["when is my electricity bill due", "what's the due date of the bill", "last date to pay the electricity bill",
                         "bill kab tak bharna hai", "by when should I pay the power bill", "when do I need to pay the bijli bill",
                         "electricity bill ki last date kya hai", "what's the deadline for the electricity bill"],
            "bill_date": ["when was the bill issued", "what's the bill date", "on which date was the electricity bill made",
                          "bill kis date ka hai", "when was this power bill generated"],
            "units": ["how many units did I use", "what's the consumption this month", "kitne units aaye",
                      "how much electricity did I consume", "how many units are on the bill"],
            "consumer": ["what's my consumer number", "what's the account number on the electricity bill", "consumer number kya hai",
                         "what is my electricity account id"],
            "surcharge": ["is there a late fee on the bill", "how much is the late surcharge", "late payment charge kitna hai",
                          "what's the penalty if I pay late"]}},
    "offer letter": {
        "titles": ["Offer Letter - {company}.pdf", "offer_letter_{y}.pdf", "appointment letter.pdf"],
        "fields": lambda r: {"company": r.choice(COMPANIES), "role": r.choice(ROLES), "name": person(r), "joining": date(r),
                             "ctc": money(r, 400000, 4500000, 10000), "notice": r.choice(["30 days", "60 days", "90 days", "two months", "three months"]),
                             "probation": r.choice(["three months", "six months", "90 days"]) if r.random() < 0.7 else None,
                             "location": r.choice(CITIES), "manager": person(r) if r.random() < 0.6 else None},
        "layouts": [
            "Dear {name}, we are pleased to offer you the position of {role} at {company}. Your date of joining will be {joining} "
            "and your place of work is {location}. Your annual CTC will be {ctc}. {prob_clause}{mgr_clause}After confirmation, "
            "the notice period is {notice}. {f}",
            "OFFER OF EMPLOYMENT\nCandidate: {name}\nDesignation: {role}\nCompany: {company}\nLocation: {location}\n"
            "Joining date: {joining}\nCost to company: {ctc} per annum\n{prob_line}Notice period: {notice}\n{mgr_line}{f}",
            "{company} is happy to welcome {name} as {role}. {f} Start date: {joining}. Base location: {location}. Total annual "
            "compensation: {ctc}. {prob_clause}Either side may end employment with {notice} notice. {mgr_clause}",
            "LETTER OF APPOINTMENT. {name} is appointed {role} with {company} at {location} from {joining}. Gross annual "
            "package {ctc}. {mgr_clause}{prob_clause}Resignation requires {notice} notice. {f}"],
        "extra": {"prob_clause": lambda v: f"You will be on probation for {v['probation']}. " if v["probation"] else "",
                  "prob_line": lambda v: f"Probation: {v['probation']}\n" if v["probation"] else "",
                  "mgr_clause": lambda v: f"You will report to {v['manager']}. " if v["manager"] else "",
                  "mgr_line": lambda v: f"Reporting manager: {v['manager']}\n" if v["manager"] else ""},
        "questions": {
            "ctc": ["what's my salary in the offer letter", "how much is the CTC", "what package did they offer",
                    "salary kitni hai offer mein", "what's the annual compensation", "how much will I earn per year",
                    "ctc kitna hai", "what's the offered salary"],
            "joining": ["when is my joining date", "when do I start the new job", "joining kab hai", "what's the start date in the offer letter",
                        "when should I join", "on which date do I join the company"],
            "notice": ["what's the notice period in my offer letter", "how much notice do I have to give", "notice period kitna hai job mein",
                       "how long is the notice period at the new job", "how many days notice before resigning"],
            "role": ["what's my role", "what position did they offer", "what's my designation", "kaunsi post mili hai",
                     "what job title is in the offer letter"],
            "probation": ["how long is the probation", "what's the probation period", "probation kitne time ka hai",
                          "how many months of probation"],
            "location": ["where is the job", "what's my work location", "which city is the job in", "job kahan hai"],
            "manager": ["who is my reporting manager", "who will I report to", "manager kaun hai", "who's my boss at the new job"],
            "company": ["which company is the offer from", "who sent the offer letter", "kis company ka offer hai"]}},
    "invoice": {
        "titles": ["invoice_{merchant}_{n}.pdf", "{merchant} order receipt.pdf", "Tax Invoice {n}.pdf"],
        "fields": lambda r: {"merchant": r.choice(MERCHANTS), "order_id": code(r, 10), "order_date": date(r),
                             "item": r.choice(ITEMS), "total": money(r, 99, 25000, 1), "payment": r.choice(["UPI", "credit card", "cash on delivery", "debit card", "net banking"]),
                             "delivery": date(r) if r.random() < 0.5 else None},
        "layouts": [
            "TAX INVOICE. Sold by {merchant}. Order ID: {order_id}. Order date: {order_date}. Item: {item}. Grand total: {total}. "
            "Paid by {payment}. {del_clause}{f}",
            "{merchant} - Order Receipt\nOrder #{order_id} placed on {order_date}\n1 x {item}\nTotal paid: {total} ({payment})\n{del_line}{f}",
            "Thanks for your order from {merchant}! Your {item} (order {order_id}) was placed on {order_date}. Amount charged {total} "
            "via {payment}. {del_clause}{f}",
            "INVOICE {order_id} | {merchant} | Date {order_date} | Product {item} | Payment mode {payment} | Invoice value {total} | {del_clause}{f}"],
        "extra": {"del_clause": lambda v: f"Delivered on {v['delivery']}. " if v["delivery"] else "",
                  "del_line": lambda v: f"Delivered {v['delivery']}\n" if v["delivery"] else ""},
        "questions": {
            "total": ["how much did I pay", "what's the total on the invoice", "how much was the order", "kitna paisa laga",
                      "what was the bill amount for this order", "how much did the order cost", "invoice ka total kitna hai"],
            "order_date": ["when did I order it", "what's the order date", "order kab kiya tha", "on which day was the order placed"],
            "order_id": ["what's the order id", "what's my order number", "order number kya hai", "give me the invoice number"],
            "payment": ["how did I pay", "what payment method did I use", "payment kaise kiya tha", "was it paid by UPI or card"],
            "item": ["what did I buy", "what's the item on the invoice", "kya order kiya tha", "which product is on the receipt"],
            "delivery": ["when was it delivered", "what's the delivery date", "delivery kab hui", "on what date did the order arrive"]}},
    "insurance policy": {
        "titles": ["insurance_policy.pdf", "{insurer} policy schedule.pdf", "health_policy_{y}.pdf"],
        "fields": lambda r: {"insurer": r.choice(INSURERS), "policy_no": code(r, 12), "holder": person(r), "sum": money(r, 200000, 5000000, 100000),
                             "premium": money(r, 3000, 60000, 100), "start": date(r), "expiry": date(r),
                             "nominee": person(r) if r.random() < 0.7 else None},
        "layouts": [
            "POLICY SCHEDULE. Insurer: {insurer}. Policy number: {policy_no}. Policy holder: {holder}. Sum insured: {sum}. "
            "Annual premium: {premium}. Period of insurance: {start} to {expiry}. {nom_clause}{f}",
            "{insurer}\nPolicy No. {policy_no}\nInsured: {holder}\nCover amount: {sum}\nPremium paid: {premium}\n"
            "Valid from {start} until {expiry}\n{nom_line}{f}",
            "This certifies that {holder} is insured by {insurer} under policy {policy_no} for {sum}. {f} The policy starts on "
            "{start} and expires on {expiry}. Premium: {premium} per year. {nom_clause}"],
        "extra": {"nom_clause": lambda v: f"Nominee: {v['nominee']}. " if v["nominee"] else "",
                  "nom_line": lambda v: f"Nominee {v['nominee']}\n" if v["nominee"] else ""},
        "questions": {
            "expiry": ["when does my insurance expire", "what's the policy expiry date", "policy kab expire hogi",
                       "till when is my insurance valid", "when do I need to renew the policy", "insurance ki validity kab tak hai"],
            "premium": ["how much is the premium", "what's my insurance premium", "premium kitna hai", "how much do I pay for insurance each year"],
            "sum": ["what's the sum insured", "how much is the cover", "insurance cover kitna hai", "what's the coverage amount"],
            "policy_no": ["what's my policy number", "policy number kya hai", "give me the insurance policy number"],
            "nominee": ["who is the nominee", "who's the nominee on my policy", "nominee kaun hai"],
            "start": ["when did the policy start", "what's the policy start date", "policy kab se hai"]}},
    "flight ticket": {
        "titles": ["e-ticket_{airline}.pdf", "Flight booking {pnr}.pdf", "boarding_pass.pdf"],
        "fields": lambda r: (lambda a: {"airline": a[0], "flight": f"{a[1]} {r.randint(100, 9999)}", "pnr": code(r, 6),
                                        "from_city": r.choice(CITIES), "to_city": r.choice(CITIES), "date": date(r),
                                        "time": f"{r.randint(0, 23):02d}:{r.choice(['00', '15', '30', '45', '10', '50'])}",
                                        "seat": f"{r.randint(1, 38)}{r.choice('ABCDEF')}" if r.random() < 0.7 else None,
                                        "terminal": f"Terminal {r.choice(['1', '2', '1A', '3'])}" if r.random() < 0.6 else None,
                                        "passenger": person(r)})(r.choice(AIRLINES)),
        "layouts": [
            "{airline} E-TICKET. Passenger: {passenger}. PNR: {pnr}. Flight {flight} from {from_city} to {to_city} on {date}, "
            "departing at {time}. {seat_clause}{term_clause}{f}",
            "BOOKING CONFIRMED\nPNR {pnr}\n{passenger}\n{flight} | {from_city} -> {to_city}\nDate {date}  Departure {time}\n{seat_line}{term_line}{f}",
            "Your flight with {airline} is confirmed. {passenger}, flight {flight} leaves {from_city} at {time} on {date} for "
            "{to_city}. Booking reference {pnr}. {term_clause}{seat_clause}{f}"],
        "extra": {"seat_clause": lambda v: f"Seat {v['seat']}. " if v["seat"] else "",
                  "seat_line": lambda v: f"Seat {v['seat']}\n" if v["seat"] else "",
                  "term_clause": lambda v: f"Departure from {v['terminal']}. " if v["terminal"] else "",
                  "term_line": lambda v: f"{v['terminal']}\n" if v["terminal"] else ""},
        "questions": {
            "time": ["what time is my flight", "when does the flight leave", "flight kitne baje hai", "what's the departure time"],
            "date": ["when is my flight", "what date is the flight", "flight kis din hai", "on which day do I fly"],
            "pnr": ["what's my PNR", "what's the booking reference", "pnr kya hai", "give me the flight PNR"],
            "flight": ["what's the flight number", "which flight am I on", "flight number kya hai"],
            "seat": ["what's my seat number", "which seat did I get", "seat number kya hai"],
            "terminal": ["which terminal is it", "what terminal do I go to", "terminal kaunsa hai"],
            "to_city": ["where am I flying to", "what's the destination", "flight kahan ja rahi hai"]}},
    "train ticket": {
        "titles": ["IRCTC ticket {pnr}.pdf", "train_ticket.pdf", "e-ticket {train}.pdf"],
        "fields": lambda r: {"pnr": code(r, 10, False), "train": f"{r.randint(10000, 22999)} {r.choice(TRAINS)}", "from_city": r.choice(CITIES),
                             "to_city": r.choice(CITIES), "date": date(r), "time": f"{r.randint(0, 23):02d}:{r.choice(['05', '20', '35', '50'])}",
                             "coach": f"{r.choice(['S', 'B', 'A', 'C'])}{r.randint(1, 12)}, berth {r.randint(1, 72)}",
                             "passenger": person(r)},
        "layouts": [
            "ELECTRONIC RESERVATION SLIP. PNR {pnr}. Train {train}. From {from_city} to {to_city}. Date of journey {date}. "
            "Departure {time}. Passenger {passenger}, coach {coach}. {f}",
            "Journey details\nPNR: {pnr}\nTrain: {train}\n{from_city} to {to_city}\n{date} at {time}\n{passenger}: {coach}\n{f}"],
        "extra": {},
        "questions": {
            "pnr": ["what's my train PNR", "pnr number kya hai", "give me the PNR of the train ticket"],
            "coach": ["what's my coach and berth", "which seat do I have on the train", "coach kaunsa hai"],
            "date": ["when is my train", "what date is the train journey", "train kis din hai"],
            "time": ["what time does the train leave", "train kitne baje hai", "what's the departure time of the train"],
            "train": ["which train am I taking", "what's the train number", "train ka naam kya hai"]}},
    "payslip": {
        "titles": ["payslip_{mon}_{y}.pdf", "Salary Slip {mon}.pdf"],
        "fields": lambda r: {"month": f"{r.choice(MONTHS)} {r.choice([2025, 2026])}", "gross": money(r, 30000, 400000, 100),
                             "net": money(r, 25000, 350000, 100), "pf": money(r, 1000, 25000, 10), "emp_id": code(r, 7),
                             "name": person(r), "company": r.choice(COMPANIES)},
        "layouts": [
            "{company} PAYSLIP for {month}. Employee: {name} ({emp_id}). Gross earnings: {gross}. Provident fund: {pf}. "
            "Net pay: {net}. {f}",
            "Salary statement - {month}\n{company}\nName {name}  ID {emp_id}\nGross {gross}\nPF deduction {pf}\nTake home {net}\n{f}"],
        "extra": {},
        "questions": {
            "net": ["what's my take home salary", "how much was credited this month", "net salary kitni hai", "what's the net pay on my payslip"],
            "gross": ["what's my gross salary", "gross kitna hai", "what are the gross earnings"],
            "pf": ["how much PF was deducted", "pf kitna kata", "what's the provident fund deduction"],
            "emp_id": ["what's my employee id", "employee id kya hai"],
            "month": ["which month is this payslip for", "payslip kis mahine ki hai"]}},
    "warranty card": {
        "titles": ["warranty_{brand}.pdf", "{brand} warranty card.pdf"],
        "fields": lambda r: (lambda p: {"brand": p[0], "product": p[1], "model": code(r, 8), "purchase": date(r),
                                        "period": r.choice(["1 year", "2 years", "3 years", "5 years", "18 months"]),
                                        "serial": code(r, 12), "service": f"1800-{r.randint(100, 999)}-{r.randint(1000, 9999)}" if r.random() < 0.6 else None})(r.choice(PRODUCTS)),
        "layouts": [
            "WARRANTY CERTIFICATE. {brand} {product}, model {model}, serial number {serial}. Date of purchase: {purchase}. "
            "This product carries a warranty of {period} from the date of purchase. {svc_clause}{f}",
            "{brand} Warranty Card\nProduct: {product}\nModel no: {model}\nSerial: {serial}\nPurchased on {purchase}\n"
            "Warranty: {period}\n{svc_line}{f}"],
        "extra": {"svc_clause": lambda v: f"For service, call {v['service']}. " if v["service"] else "",
                  "svc_line": lambda v: f"Service helpline {v['service']}\n" if v["service"] else ""},
        "questions": {
            "period": ["how long is the warranty", "what's the warranty period", "warranty kitne saal ki hai", "how many years of warranty do I have"],
            "purchase": ["when did I buy it", "what's the purchase date", "kab khareeda tha"],
            "serial": ["what's the serial number", "serial number kya hai"],
            "service": ["what's the service number", "who do I call for repair", "service center ka number kya hai"],
            "model": ["what's the model number", "model number kya hai"]}},
    "loan statement": {
        "titles": ["loan_statement.pdf", "Home loan {y}.pdf", "EMI schedule.pdf"],
        "fields": lambda r: {"amount": money(r, 100000, 9000000, 50000), "emi": money(r, 2000, 90000, 100),
                             "rate": f"{r.randint(7, 14)}.{r.choice(['0', '25', '5', '75', '1', '9'])}% per annum",
                             "tenure": f"{r.choice([12, 24, 36, 60, 120, 240])} months", "next": date(r), "account": code(r, 11, False)},
        "layouts": [
            "LOAN ACCOUNT STATEMENT. Loan account {account}. Sanctioned amount {amount}. Interest rate {rate}. Tenure {tenure}. "
            "Monthly EMI {emi}. Next EMI due on {next}. {f}",
            "Your loan {account}: principal {amount}, EMI {emi} for {tenure} at {rate}. The next instalment is due on {next}. {f}"],
        "extra": {},
        "questions": {
            "emi": ["how much is my EMI", "what's the monthly instalment", "emi kitni hai"],
            "next": ["when is the next EMI due", "agli emi kab hai", "when is my next loan payment"],
            "rate": ["what's the interest rate on my loan", "interest rate kitna hai", "what rate am I paying"],
            "tenure": ["how long is the loan", "what's the loan tenure", "loan kitne mahine ka hai"],
            "amount": ["how much was the loan", "what's the loan amount", "loan kitna liya tha"]}},
    "hotel booking": {
        "titles": ["hotel_booking.pdf", "{hotel} confirmation.pdf"],
        "fields": lambda r: {"hotel": f"Hotel {r.choice(['Sea Breeze', 'Royal Palms', 'Green Valley', 'Lake View', 'Heritage Inn'])}",
                             "checkin": date(r), "checkout": date(r), "booking": code(r, 9), "guests": f"{r.randint(1, 5)} guests",
                             "city": r.choice(CITIES), "total": money(r, 1500, 60000, 50)},
        "layouts": [
            "BOOKING CONFIRMATION. {hotel}, {city}. Booking ID {booking}. Check-in {checkin}, check-out {checkout}. {guests}. "
            "Total {total}. {f}",
            "Your stay at {hotel} in {city} is confirmed (ref {booking}) from {checkin} to {checkout} for {guests}. Amount {total}. {f}"],
        "extra": {},
        "questions": {
            "checkin": ["when is the hotel check-in", "check in kab hai", "what's my check-in date"],
            "checkout": ["when do I check out", "what's the check-out date", "checkout kab hai"],
            "booking": ["what's the hotel booking id", "booking id kya hai"],
            "total": ["how much is the hotel stay", "hotel ka total kitna hai", "what did the booking cost"]}},
}

UNIS = ["PES University", "RV College of Engineering", "IIT Madras", "BITS Pilani", "NIT Trichy", "Christ University",
        "Manipal Institute of Technology", "VIT Vellore", "Delhi University", "Anna University", "IISc Bangalore"]
DEGREES = ["B.Tech in Computer Science", "B.E. in Electronics", "M.Tech in Data Science", "BCA", "MBA", "B.Sc in Physics",
           "B.Com", "M.Sc in Mathematics"]
SKILLS = ["Python, SQL, React", "C++, Java, Docker", "PyTorch, NLP, FastAPI", "Excel, Tableau, SQL", "Go, Kubernetes, AWS",
          "Figma, UX research", "Rust, WebAssembly"]
LANGS = ["Telugu", "Hindi", "Kannada", "Tamil", "Marathi", "Bengali", "Malayalam", "Gujarati", "Sanskrit", "English"]
ORGS = ["The Central Head Office", "The Branch Manager", "The Principal", "The Registrar", "The Secretary", "The Commissioner",
        "The Editor", "The HR Manager", "The Station Master"]
EVENTS = ["Smart India Hackathon", "Epsilon Hackathon", "Google DeepMind Hackathon", "Inter-college Quiz", "ACM ICPC Regionals",
          "State Science Fair", "Startup Pitch Day"]
PLACES = ["1st Place", "2nd Place", "3rd Place", "Top 10", "Winner", "Runner-up", "Top 20"]
DOCS.update({
    "letter": {
        "titles": ["letter_{y}.pdf", "Letter to {city}.pdf", "request letter.pdf", "{city}_letter_English.pdf"],
        "fields": lambda r: {"sender": person(r) if r.random() < 0.5 else f"{r.choice('ABCDKMNPRSTV')}. {person(r)}",
                             "age": f"{r.randint(18, 95)} years", "address": f"{r.choice(['A', 'B', 'C', 'D'])}-{r.randint(101, 1204)}, "
                             f"{r.choice(STREETS)}, {r.choice(CITIES)} - {r.randint(110001, 695999)}",
                             "pin": str(r.randint(110001, 695999)), "date": date(r), "recipient": r.choice(ORGS),
                             "subject": r.choice(["Request for leave", "Submission of documents", "Change of address",
                                                  "Request for refund", "Submission of books", "Complaint about delay",
                                                  "Request for certificate", "Thanks for your support"]),
                             "language": r.choice(LANGS), "visit": date(r), "relation": r.choice(["grandson", "daughter", "son",
                                                                                                "nephew", "friend", "neighbour"])},
        "layouts": [
            "From: {sender} Age: {age} {address} Date: {date} To: {recipient} {city_pin} Subject: {subject} Respected Sir, "
            "I, {sender}, aged {age}, humbly wish to inform you that I have written the enclosed pages in {language}. "
            "Earlier, my {relation} visited your office on {visit}. {f} Yours faithfully, {sender}",
            "Date: {date}\nTo,\n{recipient}\n{city_pin}\nSubject: {subject}\nDear Sir/Madam,\nI am {sender}, {age} old, "
            "residing at {address}. The documents are written in {language}. My {relation} came on {visit}. {f}\nRegards,\n{sender}",
            "{sender} ({age}) writes on {date} to {recipient} regarding \"{subject}\". Address: {address}. {f} The papers are "
            "in {language}; my {relation} delivered some of them on {visit}.",
            "LETTER. Sender {sender}, age {age}. Written on {date}. Addressed to {recipient}, {city_pin}. Re: {subject}. "
            "Language of the enclosed books: {language}. Previous visit by {relation}: {visit}. {f}"],
        "extra": {"city_pin": lambda v: f"India - {v['pin']}"},
        "questions": {
            "age": ["how old is {sender}", "what is the age of {sender}", "how old is the sender", "what age is mentioned",
                    "umar kitni hai", "how old is the writer", "sender ki age kya hai", "how old was {sender}"],
            "sender": ["who wrote the letter", "who is the sender", "letter kisne likha", "who signed the letter",
                       "whose letter is this", "from whom is the letter"],
            "date": ["when was the letter written", "what is the date of the letter", "letter kab likha", "what date is on the letter",
                     "on which date was it sent", "when is the letter dated"],
            "pin": ["what is the pin code", "what's the pincode of the office", "pin code kya hai", "what is the postal code"],
            "recipient": ["who is the letter addressed to", "to whom is it written", "letter kisko hai", "who will receive the letter"],
            "subject": ["what is the subject", "what is the letter about", "subject kya hai", "why was the letter written"],
            "language": ["which language is it written in", "in which language are the pages", "kis bhasha mein hai",
                         "what language are the books in"],
            "visit": ["when did the {relation} visit", "when was the earlier visit", "visit kab hua tha"]}},
    "resume": {
        "titles": ["{name}_Resume.pdf", "resume.pdf", "CV_{y}.pdf", "{name} CV.pdf"],
        "fields": lambda r: {"name": person(r), "uni": r.choice(UNIS), "degree": r.choice(DEGREES),
                             "grad": f"{r.choice(MONTHS)[:3]} {r.randint(2024, 2029)}", "skills": r.choice(SKILLS),
                             "project": r.choice(["Kairos", "Kokoro", "Veritas", "Atlas", "Nimbus", "Orion", "Sentinel", "Pulse"]),
                             "metric": f"{r.randint(100, 9000)} {r.choice(['tests', 'users', 'evaluations', 'customers', 'ms p50 latency'])}",
                             "award": r.choice(PLACES), "event": r.choice(EVENTS), "city": r.choice(CITIES),
                             "company": r.choice(COMPANIES) if r.random() < 0.6 else None},
        "layouts": [
            "{NAME} SUMMARY Final-year student building software. EDUCATION {uni}, {city}, India {grad} {degree} SKILLS "
            "Languages: {skills} PROJECTS {project} | Platform GitHub Built a system validated with {metric}. {award}, {event}. "
            "{intern}{f}",
            "{name}\nEducation: {degree}, {uni} (graduating {grad})\nSkills: {skills}\nProject: {project} - reached {metric}\n"
            "Achievement: {award} at {event}\n{intern_line}{f}",
            "Curriculum Vitae of {name}. Studying {degree} at {uni}, expected {grad}. Key skills are {skills}. Built {project}, "
            "which reached {metric}. Won {award} in the {event}. {intern}",
            "RESUME | {name} | {uni} | {degree} | Graduation {grad} | Skills {skills} | {project}: {metric} | {event}: {award} | {intern}{f}"],
        "extra": {"NAME": lambda v: v["name"].upper(),
                  "intern": lambda v: f"Interned at {v['company']}. " if v["company"] else "",
                  "intern_line": lambda v: f"Internship: {v['company']}\n" if v["company"] else ""},
        "questions": {
            "uni": ["which university is {name} at", "where does {name} study", "college kaunsa hai", "which college",
                    "what university is on the resume", "where is he studying", "which institute"],
            "degree": ["what degree is it", "what is {name} studying", "course kya hai", "which degree"],
            "grad": ["when does the course end", "when is graduation", "graduation kab hai", "when will {name} graduate",
                     "when does the degree finish"],
            "skills": ["what skills are listed", "what languages does {name} know", "skills kya hai"],
            "metric": ["how many {unit} does {project} have", "what did {project} reach", "{project} ke kitne {unit}"],
            "award": ["what place did {project} win", "what did {name} win at the {event}", "{event} mein kya mila",
                      "which position at the {event}"],
            "company": ["where did {name} intern", "which company was the internship at", "internship kahan ki"]}},
})

THINGS = ["approved clips", "PNG files", "tests", "teams", "customers", "plants", "integrations", "endpoints", "modules",
          "connectors", "evaluations", "sensors", "stores", "languages", "screens", "users", "partners", "repos"]
KINDS = ["a niche IGA vendor", "an open-source database", "a payments startup", "a streaming voice agent",
         "a desktop pet app", "a weather forecasting method", "a logistics platform", "an identity governance platform",
         "a mobile game", "a research prototype", "a robotics kit", "a budgeting tool"]
LISTS = ["TOTP, SMS OTP, Email OTP and challenge questions", "ERP, MES, PLM, QMS and CMMS", "Python, Go and Rust",
         "Windows, macOS and Linux", "UPI, cards and net banking", "Slack, Teams and email", "PDF, DOCX and TXT",
         "English, Hindi and Kannada", "SSO, MFA and RBAC", "GPS, Wi-Fi and Bluetooth"]
FEATURES = ["MFA methods", "applications", "languages", "platforms", "payment options", "channels", "file types",
            "security features", "input methods"]
ENTITIES = ["Tuebora", "Pallet", "Veritas", "Kokoro", "Kairos", "Nimbus", "Orion", "Atlas", "Helix", "Quanta", "Sable",
            "Vertex", "Lumen", "Ferro"]
DOCS["project notes"] = {
    "titles": ["{name} overview.pdf", "{name}_notes.txt", "# {name} - Phase {n}.txt", "{name} use cases.pdf"],
    "fields": lambda r: (lambda things, feat: {
        "name": r.choice(ENTITIES), "kind": r.choice(KINDS), "count": f"{r.randint(2, 999):,}" if r.random() < 0.9 else
        f"{r.randint(1000, 99999):,}", "things": things, "feature": feat, "list": r.choice(LISTS),
        "percent": f"{r.randint(5, 99)}%", "targets": r.choice(["precipitation targets", "test cases", "regions", "queries",
                                                                "stores", "forecasts"]),
        "latency": f"{r.randint(20, 2000)} ms", "rivals": f"{r.randint(3, 60)} teams",
        "stage": f"Stage {r.randint(1, 9)}{r.choice(['', 'A', 'B'])}", "size": f"{r.choice([64, 128, 220, 256, 512])}×"
        f"{r.choice([64, 128, 220, 256, 512])}", "version": f"v{r.randint(1, 9)}.{r.randint(0, 20)}",
        "year": str(r.randint(2019, 2027))})(r.choice(THINGS), r.choice(FEATURES)),
    "layouts": [
        "Overview {name} is {kind}. {name}'s platform is a dynamic solution released in {year}. It supports {list} as "
        "{feature}. {stage}: install all {count} {things} at {size} each. {f}",
        "# {name} — {stage} ({version}) GOAL Ship the build. INSTALL ALL {count} {THINGS} Use {size} frames only. "
        "Supported {feature}: {list}. Skill improved for {percent} of {targets}. {f}",
        "{name} | {kind} | {version} • Built in {year} and validated with {count} {things}. • Median latency {latency}. "
        "• Beat {rivals} in the {year} competition. • {feature}: {list}. {f}",
        "In {year}, {name}, {kind}, was deployed across {count} {things}. It improved skill for {percent} of {targets} and "
        "outperformed {rivals} worldwide. Step {stage}: export icons at {size}. {f}"],
    "extra": {"THINGS": lambda v: v["things"].upper()},
    "questions": {
        "count": ["how many {things} does {name} have", "how many {things} are there", "how many {things} were used",
                  "{name} mein kitne {things} hain", "what is the number of {things}", "how many {things} are planned",
                  "how many {things} in {name}", "count of {things}"],
        "kind": ["what kind of company is {name}", "what is {name}", "what type of product is {name}", "{name} kya hai",
                 "describe {name} in a word", "what sort of thing is {name}", "what is {name} exactly"],
        "list": ["which {feature} does {name} support", "what {feature} are supported", "which {feature} are there",
                 "{name} kaunse {feature} support karta hai", "list the {feature}", "what are the supported {feature}"],
        "percent": ["for what percentage of {targets} did it improve", "what percent of {targets} improved",
                    "kitne percent {targets} improve hue", "what share of {targets} got better"],
        "latency": ["what is the latency of {name}", "how fast is {name}", "latency kitni hai", "what's the median latency"],
        "rivals": ["how many teams did {name} beat", "how many teams did it outperform", "kitni teams ko haraya",
                   "how many rivals were beaten"],
        "year": ["when was {name} built", "which year was it deployed", "kis saal bana"]}}

HELD_DOCS = {"loan statement", "hotel booking"}        # whole document types the reader never trains on


# ------------------------------------------------------------------ form layouts: any labels, any order, any style
# Real documents name the same thing many ways ("Grand total", "Invoice value", "Amount payable"). Forms are built
# from these label names in a random order and style, so the reader learns what a label means, not where a fixed
# template puts it. Every fourth name and the last two styles are kept for the test documents.
LABELS = {
    "landlord": ["Landlord", "Owner", "Lessor", "Name of owner", "Landlord name", "Licensor", "Property owner", "Owner's name"],
    "tenant": ["Tenant", "Lessee", "Tenant name", "Occupant", "Licensee", "Name of tenant", "Renter", "Resident"],
    "address": ["Property", "Premises", "Address", "Flat address", "Property address", "Location of premises",
                "Schedule property", "Rented house"],
    "rent": ["Monthly rent", "Rent", "Rent per month", "Rent amount", "Monthly rental", "License fee per month",
             "Rent payable", "Monthly charges"],
    "due": ["Rent due", "Due date", "Payable by", "Payment due", "Rent to be paid by", "Pay before", "Due on", "Payment date"],
    "deposit": ["Security deposit", "Deposit", "Refundable deposit", "Advance", "Security amount", "Caution deposit",
                "Deposit paid", "Interest-free deposit"],
    "start": ["Start date", "Commencement", "Effective from", "Agreement date", "From", "Lease start", "Begins on", "Valid from"],
    "duration": ["Term", "Duration", "Period", "Lease term", "Tenure", "Valid for", "Agreement period", "Lock-in and term"],
    "notice": ["Notice period", "Notice", "Termination notice", "Notice to vacate", "Prior notice", "Exit notice",
               "Notice required", "Vacating notice"],
    "late_fee": ["Late fee", "Late payment fee", "Penalty", "Delay charges", "Late charges", "Fine for late payment",
                 "Overdue fee", "Late penalty"],
    "consumer": ["Consumer number", "Consumer no", "Account number", "Customer ID", "Consumer ID", "Connection no",
                 "Service number", "RR number"],
    "bill_date": ["Bill date", "Billing date", "Issued on", "Date of issue", "Bill generated", "Statement date",
                  "Invoice date", "Reading date"],
    "due_date": ["Due date", "Pay by", "Last date", "Payment due", "Due on", "Pay before", "Last date to pay", "Due by"],
    "amount": ["Amount payable", "Total due", "Bill amount", "Net amount", "Amount", "Total payable", "Current bill",
               "Amount due"],
    "units": ["Units consumed", "Consumption", "Units", "Energy used", "kWh used", "Units billed", "Usage", "Total units"],
    "surcharge": ["Late surcharge", "Late payment surcharge", "Delay charges", "Penalty", "Surcharge", "Late fee",
                  "Overdue charges", "Fine"],
    "name": ["Name", "Customer", "Consumer name", "Account holder", "Employee", "Candidate", "Holder", "Billed to"],
    "company": ["Company", "Employer", "Organisation", "Firm", "Issued by", "From", "Entity", "Business"],
    "role": ["Designation", "Position", "Role", "Job title", "Post", "Title", "Offered role", "Grade and role"],
    "joining": ["Joining date", "Date of joining", "Start date", "Reporting date", "Joining on", "Employment begins",
                "Commencement", "DOJ"],
    "ctc": ["CTC", "Annual CTC", "Cost to company", "Salary", "Gross annual package", "Total compensation",
            "Annual salary", "Package"],
    "probation": ["Probation", "Probation period", "Probationary period", "Trial period", "Confirmation after",
                  "On probation for", "Probation term", "Initial probation"],
    "location": ["Location", "Work location", "Place of work", "Base location", "Office", "City", "Posting", "Work city"],
    "manager": ["Reporting manager", "Manager", "Reports to", "Supervisor", "Line manager", "Reporting to", "Team lead",
                "Report to"],
    "merchant": ["Sold by", "Seller", "Merchant", "Store", "Vendor", "Shop", "Retailer", "From"],
    "order_id": ["Order ID", "Order number", "Order no", "Invoice number", "Order #", "Reference", "Invoice no", "Txn ID"],
    "order_date": ["Order date", "Ordered on", "Date", "Purchase date", "Order placed", "Invoice date", "Bought on",
                   "Date of order"],
    "item": ["Item", "Product", "Description", "Article", "Item name", "Goods", "Particulars", "Product name"],
    "total": ["Grand total", "Total", "Amount paid", "Invoice value", "Order total", "Total amount", "Amount charged",
              "Net payable"],
    "payment": ["Payment mode", "Paid by", "Payment method", "Payment", "Mode of payment", "Paid via", "Method",
                "Payment type"],
    "delivery": ["Delivered on", "Delivery date", "Delivered", "Received on", "Date of delivery", "Arrived on",
                 "Delivery", "Handed over on"],
    "insurer": ["Insurer", "Insurance company", "Provider", "Issued by", "Company", "Underwriter", "Insured by", "Carrier"],
    "policy_no": ["Policy number", "Policy no", "Policy ID", "Certificate no", "Policy #", "Policy ref", "Contract no",
                  "Member ID"],
    "holder": ["Policy holder", "Insured", "Proposer", "Insured person", "Name of insured", "Holder", "Member", "Customer"],
    "sum": ["Sum insured", "Cover amount", "Coverage", "Sum assured", "Cover", "Insured amount", "Total cover", "Limit"],
    "premium": ["Premium", "Annual premium", "Premium paid", "Premium amount", "Yearly premium", "Total premium",
                "Premium payable", "Cost"],
    "expiry": ["Expiry date", "Valid till", "Expires on", "Policy end date", "Valid until", "Renewal due", "Expiry",
               "Cover ends"],
    "nominee": ["Nominee", "Nominee name", "Beneficiary", "Nominated person", "Nominee details", "Claimant",
                "Successor", "Nominee (relation)"],
    "airline": ["Airline", "Carrier", "Operated by", "Flight by", "Airline name", "Operator", "Carrier name", "Airways"],
    "flight": ["Flight", "Flight number", "Flight no", "Flight #", "Service", "Flight code", "Flight ID", "Flight details"],
    "pnr": ["PNR", "Booking reference", "PNR number", "Booking ID", "Confirmation code", "Reference", "Booking ref",
            "Record locator"],
    "from_city": ["From", "Origin", "Departure city", "Leaving from", "Boarding at", "Source", "Departs from", "Start"],
    "to_city": ["To", "Destination", "Arrival city", "Going to", "Arriving at", "Drop", "Arrives at", "End"],
    "date": ["Date", "Travel date", "Date of journey", "Journey date", "Departure date", "On", "Flight date", "Trip date"],
    "time": ["Departure", "Departure time", "Departs", "Time", "Leaves at", "Scheduled departure", "STD", "Boarding time"],
    "seat": ["Seat", "Seat number", "Seat no", "Assigned seat", "Seat #", "Your seat", "Seat allotted", "Seating"],
    "terminal": ["Terminal", "Departure terminal", "Gate area", "From terminal", "Terminal no", "Check-in at",
                 "Terminal building", "Depart from"],
    "passenger": ["Passenger", "Name", "Traveller", "Guest", "Passenger name", "Traveler", "Pax", "Name of passenger"],
    "train": ["Train", "Train number", "Train no", "Train name", "Service", "Train #", "Train no and name", "Train details"],
    "coach": ["Coach / berth", "Berth", "Coach", "Seat / berth", "Allotted berth", "Coach and seat", "Current status",
              "Booking status"],
    "month": ["Pay period", "Month", "Salary month", "For the month of", "Payslip for", "Period", "Pay month", "Month of"],
    "gross": ["Gross earnings", "Gross", "Gross salary", "Total earnings", "Gross pay", "Earnings", "Total gross",
              "Gross amount"],
    "net": ["Net pay", "Take home", "Net salary", "Net amount", "Amount credited", "Net payable", "In hand", "Net earnings"],
    "pf": ["PF", "Provident fund", "PF deduction", "EPF", "PF contribution", "Employee PF", "Provident fund deduction",
           "EPF deducted"],
    "emp_id": ["Employee ID", "Emp ID", "Employee code", "Staff ID", "Emp no", "Employee number", "ID", "Personnel no"],
    "brand": ["Brand", "Make", "Manufacturer", "Company", "Made by", "Brand name", "OEM", "Maker"],
    "product": ["Product", "Item", "Appliance", "Device", "Model name", "Product type", "Unit", "Equipment"],
    "model": ["Model", "Model no", "Model number", "Model #", "Variant", "Model code", "Type", "Product code"],
    "purchase": ["Purchase date", "Date of purchase", "Bought on", "Invoice date", "Purchased on", "Sale date",
                 "Date of sale", "Purchase"],
    "period": ["Warranty", "Warranty period", "Coverage", "Guarantee", "Warranty term", "Valid for", "Warranty duration",
               "Covered for"],
    "serial": ["Serial number", "Serial no", "S/N", "Serial", "IMEI / serial", "Unit serial", "SN", "Serial #"],
    "service": ["Service helpline", "Customer care", "Service number", "Helpline", "Support", "Call us", "Toll free",
                "Service centre"],
    "emi": ["EMI", "Monthly EMI", "Instalment", "Monthly instalment", "EMI amount", "Installment", "Monthly payment",
            "EMI due"],
    "next": ["Next EMI", "Next due date", "Next instalment", "Due on", "Next payment", "Upcoming EMI", "Next debit",
             "Next due"],
    "rate": ["Interest rate", "Rate", "ROI", "Rate of interest", "Interest", "Annual rate", "Applicable rate", "Rate p.a."],
    "tenure": ["Tenure", "Loan tenure", "Term", "Duration", "Repayment period", "Loan term", "Period", "Months"],
    "account": ["Loan account", "Account number", "Loan no", "Account", "Loan ID", "A/c no", "Loan account no",
                "Reference no"],
    "hotel": ["Hotel", "Property", "Stay at", "Hotel name", "Accommodation", "Resort", "Venue", "Lodging"],
    "checkin": ["Check-in", "Check in", "Arrival", "Check-in date", "Arriving", "From", "Arrival date", "Stay from"],
    "checkout": ["Check-out", "Check out", "Departure", "Check-out date", "Leaving", "To", "Departure date", "Stay until"],
    "booking": ["Booking ID", "Confirmation no", "Reservation no", "Booking ref", "Reference", "Booking number",
                "Confirmation", "Reservation ID"],
    "guests": ["Guests", "Occupancy", "No. of guests", "Persons", "Adults", "Guest count", "Pax", "Rooms and guests"],
    "city": ["City", "Location", "Destination", "Place", "Town", "Area", "City / town", "Where"],
    "sender": ["From", "Sender", "Written by", "Name", "Applicant", "Signed", "Submitted by", "Yours faithfully"],
    "age": ["Age", "Aged", "Age (years)", "Years old", "Current age", "Age of applicant", "Age as on date", "Umr"],
    "pin": ["PIN", "Pin code", "Postal code", "PIN code", "Pincode", "Zip", "Post code", "Postal PIN"],
    "recipient": ["To", "Addressed to", "Recipient", "Attention", "For", "Kind attention", "Sent to", "Office"],
    "subject": ["Subject", "Re", "Regarding", "Sub", "Topic", "About", "Matter", "Purpose"],
    "language": ["Language", "Written in", "Script", "Medium", "Language of books", "Bhasha", "Text language", "In"],
    "visit": ["Earlier visit", "Visited on", "Previous visit", "Came on", "Visit date", "Delivered on", "Handed over on",
              "Last visit"],
    "relation": ["Relation", "Relative", "Visited by", "Through", "Delivered by", "Sent with", "Brought by", "Via"],
    "uni": ["University", "College", "Institute", "Education", "School", "Alma mater", "Institution", "Studying at"],
    "degree": ["Degree", "Course", "Program", "Qualification", "Major", "Pursuing", "Stream", "Branch"],
    "grad": ["Graduation", "Expected", "Batch", "Graduating", "Completion", "Class of", "Ends", "Passing out"],
    "skills": ["Skills", "Languages", "Tech stack", "Tools", "Expertise", "Core skills", "Technologies", "Proficient in"],
    "project": ["Project", "Built", "Key project", "Work", "Product", "Side project", "Highlight", "Project name"],
    "metric": ["Result", "Scale", "Validated with", "Impact", "Reached", "Numbers", "Outcome", "Metric"],
    "award": ["Award", "Achievement", "Rank", "Result", "Prize", "Placed", "Honour", "Position"],
    "event": ["Event", "Competition", "Hackathon", "Contest", "At", "Venue", "Challenge", "Program"],
    "kind": ["Category", "Type", "What it is", "Segment", "Kind", "Positioning", "Class", "Domain"],
    "count": ["Count", "Total", "Number", "Quantity", "How many", "Units", "Size of set", "No."],
    "list": ["Supported", "Supports", "Options", "Includes", "Covers", "Available", "Works with", "Compatible"],
    "percent": ["Improved", "Share", "Coverage", "Percent", "Gain", "Better for", "Improved for", "Rate"],
    "latency": ["Latency", "p50", "Response time", "Median latency", "Speed", "Delay", "Round trip", "Time to reply"],
    "rivals": ["Beat", "Outperformed", "Rivals beaten", "Competition", "Ahead of", "Won against", "Ranked above", "Beat teams"],
    "stage": ["Stage", "Step", "Phase", "Milestone", "Section", "Part", "Task", "Checkpoint"],
    "size": ["Size", "Frame", "Dimensions", "Resolution", "Canvas", "Pixels", "Icon size", "Format"],
    "version": ["Version", "Build", "Release", "Rev", "v", "Edition", "Tag", "Revision"],
}
STYLES = ["lines", "colon_lines", "pipes", "dashes", "table", "sentences", "spaced", "bullets"]


def form_text(rng: random.Random, kind: str, v: dict, split: str) -> str:
    test = split == "test"
    styles = STYLES[-2:] if test else STYLES[:-2]
    style = rng.choice(styles)
    fields = [k for k, x in v.items() if x is not None and k not in ("things", "feature", "targets")]
    rng.shuffle(fields)
    parts = []
    for k in fields:
        names = LABELS.get(k, [k.replace("_", " ").title()])
        names = [n for i, n in enumerate(names) if (i % 4 == 3) == test] or names
        lab = rng.choice(names)
        if kind == "project notes":                     # "Approved clips: 13", "MFA methods: TOTP, ...", "Name: Pallet"
            lab = {"count": str(v.get("things", lab)).capitalize(), "list": str(v.get("feature", lab)).capitalize(),
                   "percent": f"Improved {v.get('targets', '')}".strip(), "name": rng.choice(["Name", "Product", "Project"])
                   }.get(k, lab)
        lab = lab.upper() if rng.random() < 0.15 else lab
        val = v[k]
        parts.append({"lines": f"{lab}: {val}", "colon_lines": f"{lab} : {val}", "pipes": f"{lab} {val}",
                      "dashes": f"{lab} - {val}", "table": f"{lab}\t{val}", "sentences": f"{lab} is {val}.",
                      "spaced": f"{lab}    {val}", "bullets": f"* {lab}: {val}"}[style])
    head = rng.choice([kind.upper(), kind.title(), f"{kind.title()} details", "Summary", ""])
    sep = {"pipes": " | ", "sentences": " "}.get(style, "\n" if rng.random() < 0.7 else ". ")
    body = sep.join(parts)
    filler = " ".join(rng.sample(FILLER, rng.randint(0, 2)))
    return "\n".join(x for x in (head, body, filler) if x).strip()


def make_doc(rng: random.Random, kind: str, split: str) -> tuple[str, str, dict]:
    spec = DOCS[kind]
    v = spec["fields"](rng)
    layouts = spec["layouts"]
    if rng.random() < 0.5:                                       # a form built from label names
        text = form_text(rng, kind, v, split)
        if rng.random() < 0.5:                                   # PDF text often comes out as one run-on line
            text = " ".join(text.split())
    else:                                                        # a written layout
        pool = [t for i, t in enumerate(layouts) if (i % 4 == 3) == (split == "test")] or layouts
        tpl = rng.choice(pool)
        extras = {k: f(v) for k, f in spec["extra"].items()}
        filler = lambda: " ".join(rng.sample(FILLER, rng.randint(0, 2)))         # noqa: E731
        text = tpl.format(**{k: (x if x is not None else "") for k, x in v.items()}, **extras, f=filler())
        text = " ".join(text.replace("{f}", "").split()) if rng.random() < 0.7 else text.strip()
    title = rng.choice(spec["titles"]).format(y=rng.choice([2024, 2025, 2026]), mon=rng.choice(MONTHS)[:3],
                                              city=rng.choice(CITIES), company=v.get("company", "company"),
                                              merchant=v.get("merchant", "shop"), n=rng.randint(100, 9999),
                                              insurer=v.get("insurer", "insurer").split()[0], airline=v.get("airline", "air"),
                                              pnr=v.get("pnr", "x"), train=(v.get("train", "train express").split() + ["train"])[-2],
                                              brand=v.get("brand", "brand"), hotel=v.get("hotel", "hotel"),
                                              name=str(v.get("name", "my")).replace(" ", "_"))
    present = {k: x for k, x in v.items() if x is not None and str(x) in text}
    return title, text, present


class _Fill(dict):
    GENERIC = {"sender": "the sender", "name": "the candidate", "relation": "relative", "project": "the project",
               "unit": "users", "event": "hackathon"}

    def __missing__(self, key):
        return self.GENERIC.get(key, "it")


def question_for(rng: random.Random, kind: str, field: str, split: str, values: dict | None = None) -> str:
    qs = DOCS[kind]["questions"][field]
    slot = {"val": 6, "test": 7}.get(split)
    pool = [q for i, q in enumerate(qs) if (i % 8 == slot if slot is not None else i % 8 < 6)] if len(qs) >= 8 else qs
    q = rng.choice(pool or qs)
    v = dict(values or {})
    if "metric" in v:
        v["unit"] = str(v["metric"]).split(" ", 1)[-1].split()[0]
    if "things" in v:                                            # "how many {things}": the words, not the number
        v["things"] = str(v["things"])
    if "sender" in v and rng.random() < 0.5:                      # people often say just the name, initials dropped
        v["sender"] = re.sub(r"^[A-Z]\. ", "", str(v["sender"]))
    q = q.format_map(_Fill({k: str(x) for k, x in v.items()}))
    if rng.random() < 0.3 and kind not in q:
        q += rng.choice([f" in my {kind}", f" according to my {kind}", f" on the {kind}", ""])
    if rng.random() < 0.2:
        q = q.capitalize() + "?"
    return q


def example(rng: random.Random, split: str) -> dict:
    if split == "test":       # new document types, or new layouts of familiar ones
        kinds = sorted(HELD_DOCS) + [k for k, s in DOCS.items() if len(s["layouts"]) >= 4 and k not in HELD_DOCS]
    else:
        kinds = [k for k in DOCS if k not in HELD_DOCS]
    kind = rng.choice(kinds)
    title, text, present = make_doc(rng, kind, split)
    passages = [[title, text]]
    asked = list(DOCS[kind]["questions"])
    if rng.random() < 0.8:                                    # answerable
        options = [f for f in asked if f in present]
        field = rng.choice(options)
        answer = str(present[field])
    else:                                                     # not in this document
        missing = [f for f in asked if f not in present]
        if missing and rng.random() < 0.6:
            field = rng.choice(missing)
        else:                                                 # a question meant for another kind of document
            other = rng.choice([k for k in DOCS if k != kind])
            field = rng.choice(list(DOCS[other]["questions"]))
            kind = other
        answer = None
    q = question_for(rng, kind, field, split, present)
    if rng.random() < 0.4:                                    # a second document beside it
        other_kind = rng.choice([k for k in kinds if k != kind] or kinds)
        t2, x2, _ = make_doc(rng, other_kind, split)
        passages.insert(rng.randint(0, 1), [t2, x2])
    return {"passages": passages, "question": q, "answer": answer, "kind": kind, "field": field}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--out", type=Path, default=Path("data/docqa"))
    ap.add_argument("--seed", type=int, default=36)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    sizes = {"train": args.n, "val": max(100, args.n // 50), "test": max(200, args.n // 50)}
    for split, n in sizes.items():
        with open(args.out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for _ in range(n):
                f.write(json.dumps(example(rng, split), ensure_ascii=False) + "\n")
    print(f"wrote {sizes} document questions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
