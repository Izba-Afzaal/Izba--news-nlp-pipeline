# Step 1 Report: Balanced RSS News Scraping (CSV)

- **Generated (UTC):** `2026-11-28T08:47:46.593047+00:00`
- **Status:** `COMPLETE`
- **Config Hash:** `44370a6572c3` | **Snapshot:** `step_01_scrape_20261128_075354_44370a6572c3.yaml`
- **Target:** `70,000` articles (`7` categories × `10,000` each)
- **Collected:** `70,000` articles | **Session Elapsed:** `3197.3s`
- **CSV Output:** `data/raw/articles_raw.csv`
- **Checkpoint Directory:** `data/raw/checkpoints`

## 1. Category Balance Check

| Category | Collected | Target | Progress |
| --- | ---: | ---: | ---: |
| `health` | 10,000 | 10,000 | 100.0% |
| `politics` | 10,000 | 10,000 | 100.0% |
| `technology` | 10,000 | 10,000 | 100.0% |
| `stock` | 10,000 | 10,000 | 100.0% |
| `business` | 10,000 | 10,000 | 100.0% |
| `energy` | 10,000 | 10,000 | 100.0% |
| `sports` | 10,000 | 10,000 | 100.0% |

## 2. Data Integrity & Quality Verification

- **Duplicate URLs:** `0` (must be `0`)
- **Duplicate Titles:** `0` (must be `0`)
- **Null Counts (All Required Fields):** `{'category': 0, 'url': 0, 'title': 0, 'description': 0, 'full_content': 0, 'author': 0, 'published_time': 0, 'metadata': 0}`
- **Avg Title Length:** `72.6` chars
- **Avg Description Length:** `155.6` chars
- **Avg Full Content Length:** `953.6` words

## 3. Sample Verifiable Exact URLs

| Category | Source | Title | Exact URL |
| --- | --- | --- | --- |
| `health` | HIT Consultant | West Monroe 2027 Healthcare & Life Sciences Outlook: Four Core Trends, 2026 Midt | https://hitconsultant.net/2026/11/27/west-monroe-2027-healthcare-life-sciences-outlook-ai-governance-midterms-ma |
| `politics` | Reason | Americans Didn't Vote for Socialism in the Midterms. They Voted Against Republic | https://reason.com/2026/11/27/americans-didnt-vote-for-socialism-in-the-midterms-they-voted-against-republicans |
| `health` | HIT Consultant | Waystar to Bring Revenue Cycle Intelligence to Google Cloud’s Gemini for Healthc | https://hitconsultant.net/2026/11/25/waystar-brings-revenue-cycle-intelligence-google-cloud-gemini-for-healthcare |
| `politics` | Reason | Brickbat: Vous Ne Pouvez Pas Dire Ça | https://reason.com/2026/11/27/brickbat-vous-ne-pouvez-pas-dire-ca |
| `technology` | Electrek | Toyota confirms the Highlander 9X will launch as its first EREV with top-tier te | https://electrek.co/2026/11/27/toyota-confirms-highlander-9x-first-erev-top-tier-tech |
| `technology` | Electrek | Used Tesla Cybertruck prices jump after Musk kills it, one asks $150K | https://electrek.co/2026/11/27/used-cybertruck-prices-jump-after-tesla-kills-it |
| `stock` | 24/7 Wall St | More Than 15% of American Families Own a Private Business. In the Top 10% by Inc | https://247wallst.com/personal-finance/2026/11/27/more-than-15-of-american-families-own-a-private-business-in-the-top-10-by-income-its-40-and-in-the-bottom-half-its-8 |
| `stock` | 24/7 Wall St | NuScale Is Still Down 33% in a Month. Will SMR Stock Hit $2 or $5 First? | https://247wallst.com/investing/2026/11/27/nuscale-is-still-down-33-in-a-month-will-smr-stock-hit-2-or-5-first |
| `sports` | ClutchPoints | Pablo Torre thinks NBA could’ve forced Steve Ballmer to sell the Clippers based  | https://clutchpoints.com/nba/los-angeles-clippers/clippers-news-pablo-torre-thinks-nba-couldve-forced-steve-ballmer-sell-based-on-investigation-findings |
| `sports` | ClutchPoints | Hawks vs. Celtics NBA Cup injury report: Mitchell Robinson is sick for winner-ta | https://clutchpoints.com/nba/boston-celtics/hawks-vs-celtics-injury-report-mitchell-robinson |
| `energy` | CleanTechnica | The Proof Is In The Lettuce: Perovskite Makes Things Grow Better | https://cleantechnica.com/2026/11/27/perovskite-solar-quantum-dots-lettuce-water-conservation-ubiqd |
| `energy` | CleanTechnica | DTE Energy Advances New Michigan Solar Projects to Create Jobs & Save Customers  | https://cleantechnica.com/2026/11/25/dte-energy-advances-new-michigan-solar-projects-to-create-jobs-save-customers-money-on-fuel-costs |
| `business` | PYMNTS | Amazon, CVS and Walmart Compete to Help Patients Pick Their Care | https://pymnts.com/healthcare/2026/amazon-cvs-and-walmart-compete-to-help-patients-pick-their-care |
| `business` | PYMNTS | AI Helps Merchants Stop Holiday Fraud Without Losing Good Customers | https://pymnts.com/cybersecurity/fraud-prevention/2026/ai-helps-merchants-stop-holiday-fraud-without-losing-good-customers |

## 4. Per-Source Breakdown

| Category | Source | Articles |
| --- | --- | ---: |
| `business` | Wolf Street | 1,374 |
| `business` | Crowdfund Insider | 1,357 |
| `business` | WorkLife | 1,292 |
| `business` | Modern Retail | 1,281 |
| `business` | Small Business Trends | 1,209 |
| `business` | Naked Capitalism | 1,083 |
| `business` | Financial Samurai | 872 |
| `business` | Digiday | 603 |
| `business` | PYMNTS | 390 |
| `business` | FreightWaves | 250 |
| `business` | Marginal Revolution | 48 |
| `business` | BBC Business | 43 |
| `business` | CNBC Top News | 30 |
| `business` | CNBC Business | 30 |
| `business` | CNBC Finance | 25 |
| `business` | Calculated Risk | 25 |
| `business` | ZeroHedge | 24 |
| `business` | Retail Dive | 10 |
| `business` | Banking Dive | 10 |
| `business` | Supply Chain Dive | 10 |
| `business` | Fortune | 10 |
| `business` | Entrepreneur | 10 |
| `business` | NPR Business | 8 |
| `business` | PaymentsDive | 6 |
| `energy` | CleanTechnica | 4,695 |
| `energy` | Carbon Brief | 1,437 |
| `energy` | Power Magazine | 1,241 |
| `energy` | PV Magazine USA | 1,237 |
| `energy` | Inside Climate News | 1,229 |
| `energy` | World Nuclear News | 52 |
| `energy` | Offshore Energy | 50 |
| `energy` | Windpower Monthly | 20 |
| `energy` | Rigzone | 19 |
| `energy` | OilPrice | 15 |
| `energy` | Natural Gas Intel | 5 |
| `health` | STAT News | 3,979 |
| `health` | HIT Consultant | 3,530 |
| `health` | Science-Based Medicine | 2,120 |
| `health` | WHO News | 82 |
| `health` | ScienceDaily Health | 60 |
| `health` | BBC Health | 47 |
| `health` | NutritionFacts | 30 |
| `health` | AJMC | 30 |
| `health` | Fierce Healthcare | 25 |
| `health` | The Conversation Health | 25 |
| `health` | KevinMD | 20 |
| `health` | Mad in America | 20 |
| `health` | NPR Health | 10 |
| `health` | News-Medical | 10 |
| `health` | BioPharma Dive | 10 |
| `health` | Public Health Post | 2 |
| `politics` | Reason | 4,068 |
| `politics` | National Review | 1,982 |
| `politics` | The Intercept | 1,938 |
| `politics` | Talking Points Memo | 961 |
| `politics` | Mother Jones Politics | 883 |
| `politics` | Roll Call | 93 |
| `politics` | BBC Politics | 55 |
| `politics` | NPR Politics | 10 |
| `politics` | Vox Politics | 10 |
| `sports` | ClutchPoints | 6,280 |
| `sports` | Pro Hockey Rumors | 1,247 |
| `sports` | MLB Trade Rumors | 1,192 |
| `sports` | Awful Announcing | 1,163 |
| `sports` | Yahoo Sports | 47 |
| `sports` | CBS Sports | 34 |
| `sports` | Sportsnaut | 23 |
| `sports` | Pro Football Rumors | 14 |
| `stock` | 24/7 Wall St | 5,143 |
| `stock` | ETF Trends | 2,431 |
| `stock` | InvestorPlace | 2,307 |
| `stock` | Motley Fool | 46 |
| `stock` | TradingView News | 27 |
| `stock` | FXEmpire Stocks | 20 |
| `stock` | Seeking Alpha Market News | 16 |
| `stock` | AlphaStreet | 10 |
| `technology` | Electrek | 3,961 |
| `technology` | 9to5Google | 2,713 |
| `technology` | 9to5Mac | 2,474 |
| `technology` | Gizmodo | 513 |
| `technology` | TechCrunch | 240 |
| `technology` | Wired | 49 |
| `technology` | Mashable Tech | 19 |
| `technology` | BBC Technology | 13 |
| `technology` | The Verge | 10 |
| `technology` | VentureBeat | 7 |
| `technology` | The Register | 1 |

## 5. Top Filtering / Rejection Reasons (Quality Gate)

| Status:Reason | Count |
| --- | ---: |
| `duplicate:hash_collision` | 1,491 |
| `failed:http_403` | 1,042 |
| `failed:http_429` | 636 |
| `rejected:invalid_title_length` | 524 |
| `failed:ConnectionError` | 379 |
| `rejected:title_too_few_words` | 355 |
| `failed:SSLError` | 321 |
| `rejected:content_too_short_words` | 262 |
| `rejected:invalid_description_length` | 144 |
| `rejected:corrupted_text` | 130 |
| `rejected:content_too_short_chars` | 100 |
| `rejected:too_old_date` | 93 |
| `failed:ConnectTimeout` | 68 |
| `rejected:non_english` | 66 |
| `failed:ReadTimeout` | 35 |
