# Intent Taxonomy (`AmazonHelp`)

This project classifies incoming customer support messages into **7 mutually exclusive intents** designed around e-commerce, delivery, digital services, and account support (`AmazonHelp` on Twitter).

---

## 1. `order_delivery`
- **Definition:** Questions or issues about package tracking, late/missing deliveries, wrong items received, carrier handoffs, Prime shipping speed, or order cancellation/modification before delivery.
- **Examples:**
  1. *"My Prime package was supposed to arrive yesterday and tracking hasn't updated in 3 days."*
  2. *"Driver marked my order as delivered, but nothing is at my front door."*

## 2. `refund_billing`
- **Definition:** Requests or disputes regarding refunds, return credits, duplicate charges, unexpected Prime membership charges, gift card balances, or promo code/billing discrepancies.
- **Examples:**
  1. *"I returned the headphones two weeks ago and still haven't received my refund."*
  2. *"Why was I charged $14.99 twice on my credit card this morning?"*

## 3. `account_login`
- **Definition:** Difficulty signing in, locked/suspended accounts, password resets, two-factor authentication (2FA) issues, or updating account email/phone/address details.
- **Examples:**
  1. *"My account got locked after I tried to sign in from a new phone and I can't get the OTP."*
  2. *"I'm locked out of my account and the password reset link says expired."*

## 4. `technical_problem`
- **Definition:** Bugs, crashes, playback failures, or hardware/software errors with the website, mobile app, Kindle, Fire TV, Alexa/Echo, or Prime Video streaming.
- **Examples:**
  1. *"Prime Video keeps crashing with error 1060 every time I try to play a movie on my TV."*
  2. *"The shopping app freezes on the checkout screen on iOS."*

## 5. `product_question`
- **Definition:** Pre-purchase or post-purchase questions about product specifications, compatibility, availability, sizing, warranty coverage, or how a feature/service works.
- **Examples:**
  1. *"Does the new Kindle Paperwhite support Audible over Bluetooth?"*
  2. *"When will this item be back in stock and does it come with a 1-year warranty?"*

## 6. `complaint_feedback`
- **Definition:** General dissatisfaction, service criticism, rude driver/agent feedback, packaging complaints, or positive/negative brand feedback without a single narrow transactional request.
- **Examples:**
  1. *"Your customer service chat hung up on me twice today, this is unacceptable."*
  2. *"Why do you keep shipping tiny items in giant boxes with tons of plastic?"*

## 7. `other`
- **Definition:** Greetings, spam, unclear/ambiguous one-word messages, off-topic tweets, or messages that cannot be mapped to any of the six categories above.
- **Examples:**
  1. *"Hey, are you guys around right now?"*
  2. *"Check out my link!"*
