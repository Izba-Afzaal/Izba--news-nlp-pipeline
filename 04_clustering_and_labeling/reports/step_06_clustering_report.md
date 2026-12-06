# Step 6 Report: Unsupervised Clustering on Full 384D Entity-Enriched Embeddings (No Reduction)

- **Generated (UTC):** `2026-11-30T16:21:09.455055+00:00`
- **Feature Space:** `Full 384D Entity-Enriched all-MiniLM-L6-v2 Embeddings (No Dimensionality Reduction)` (`69,975 x 384`, zero `Category` leakage)
- **Selected Algorithm:** `K-Means (k=7, n_init=20, random_state=42)` — Spherical/Cosine K-Means on L2-normalized vectors
- **Cosine Silhouette:** `0.0984` | **DBI:** `3.8415` | **Imbalance Ratio:** `2.11x`
- **Mean Intra-Cluster Cosine Similarity:** `0.4782`
- **Mean / Min Inter-Cluster Cosine Distance:** `0.6334` / `0.4215`

## Cluster Sizes & Intra-Cluster Cohesion

| Cluster_ID | Articles | Share (%) | Intra-Cluster Cosine Sim |
| ---: | ---: | ---: | ---: |
| `0` | 11,484 | 16.41% | 0.3874 |
| `1` | 9,843 | 14.07% | 0.5064 |
| `2` | 6,281 | 8.98% | 0.5569 |
| `3` | 10,727 | 15.33% | 0.4213 |
| `4` | 10,115 | 14.46% | 0.4935 |
| `5` | 13,284 | 18.98% | 0.5015 |
| `6` | 8,241 | 11.78% | 0.4806 |

## Manual Inspection Samples (Top 5 Closest to Each Centroid)

### Cluster `0` (11,484 articles)
1. **After Banishing Journalists for Writing 'Purposely Negative' Stories, Trump Invokes 'National Security'** *(Source: Reason, cos_dist=0.3162)*
   - **Entities:** Trump Invokes ' (ORG); National Security' (ORG); Donald Trump (PERSON); CNN (ORG); MS NOW (ORG); Politico (PERSON); the White House (ORG); Brett Shumate (ORG); 
   - **Summary:** President Donald Trump abruptly banned CNN, MS NOW, and Politico from the White House, initially citing consistently negative reporting of fake news. In response to a subsequent lawsuit filed by the news outlets, government lawyers have att...
2. **Judge Finds Rubio and Noem Intentionally Targeted Pro-Palestine Activists to Chill Speech** *(Source: The Intercept, cos_dist=0.3209)*
   - **Entities:** Finds Rubio (PERSON); Noem Intentionally Targeted Pro-Palestine Activists (ORG); Chill Speech (PERSON); William G. Young (PERSON); Trump (PERSON); pro-Palestine
   - **Summary:** Federal Judge William G. Young ruled that the Trump administration unconstitutionally targeted noncitizens for pro-Palestine advocacy to suppress political speech. The landmark opinion found that Secretary of State Marco Rubio and Homeland ...
3. **President Trump's Legal Argument in Support of Excluding CNN, MS NOW, and Politico from the White House** *(Source: Reason, cos_dist=0.327)*
   - **Entities:** Trump (PERSON); CNN (ORG); MS NOW (ORG); Politico (PERSON); the White House (ORG); White House (ORG); U.S. (GPE); Timothy Kelly (PERSON)
   - **Summary:** The Trump administration's legal team filed an opposition brief defending the exclusion of CNN, MS NOW, and Politico from White House press areas. Government lawyers argued that even if parts of the White House grounds are classified as non...
4. **How Politico's Negligence and Ignorance Helped Float Another DHS Lie** *(Source: Talking Points Memo, cos_dist=0.3281)*
   - **Entities:** Politico (ORG); the Department of Homeland Security (ORG); California (GPE); Trump (PERSON)
   - **Summary:** Political reporting from outlets like Politico has amplified unsubstantiated claims by the Department of Homeland Security regarding thousands of non-citizens on voter rolls in California and other states. Critics argue that repeating these...
5. **New Attack Launched Against Trump's Corrupt US Attorney Scheme** *(Source: Talking Points Memo, cos_dist=0.3283)*
   - **Entities:** US (GPE); Trump (PERSON); Alina Habba (ORG); Lindsey Halligan (PERSON); U.S. (GPE); Senate (ORG); Appointments Clause (ORG); Seattle (GPE); the Department of Ju
   - **Summary:** President Trump has utilized temporary appointments to install allies like Alina Habba and Lindsey Halligan as U.S. attorneys, bypassing Senate confirmation processes. This strategy aims to exert executive control over federal prosecutors i...

### Cluster `1` (9,843 articles)
1. **Commanders WR Treylon Burks gets injury downgrade for Giants TNF game, but Dan Quinn isn't worried** *(Source: ClutchPoints, cos_dist=0.2706)*
   - **Entities:** Commanders WR Treylon Burks (ORG); Giants (ORG); Dan Quinn (PERSON); Washington Commanders (ORG); Treylon Burks (ORG); the New York Giants (ORG); Burks (PERSON)
   - **Summary:** Washington Commanders wide receiver Treylon Burks missed practice due to a foot injury, raising doubts about his availability for the upcoming Thursday Night Football game against the New York Giants. Head coach Dan Quinn downplayed the abs...
2. **Packers reveal Micah Parsons, Josh Jacobs official injury status for Rams clash** *(Source: ClutchPoints, cos_dist=0.2708)*
   - **Entities:** Josh Jacobs (PERSON); Rams (PERSON); The Green Bay Packers (ORG); Micah Parsons (ORG); NFC (ORG); the Los Angeles Rams (ORG); ACL (ORG); Jacobs (ORG); Matt LaFl
   - **Summary:** The Green Bay Packers have listed edge rusher Micah Parsons and running back Josh Jacobs as questionable ahead of their NFC showdown against the Los Angeles Rams. Parsons is expected to make his return from an ACL injury sustained last seas...
3. **Browns' Harold Fannin Jr. injury upgrade is good news for pivotal Raiders clash** *(Source: ClutchPoints, cos_dist=0.2761)*
   - **Entities:** Browns (PERSON); Harold Fannin Jr. (PERSON); Raiders (PERSON); Cleveland Browns (ORG); the Las Vegas Raiders (ORG); the New Orleans Saints (ORG); Cleveland (GPE
   - **Summary:** The Cleveland Browns announced that tight end Harold Fannin Jr. was a full participant in Thursday's practice, upgrading his status as he manages a recurring groin injury ahead of their Sunday Night Football game against the Las Vegas Raide...
4. **Hawks need Jalen Johnson to fix fatal flaw, Kingston Flemings to grow up fast after CJ McCollum injury** *(Source: ClutchPoints, cos_dist=0.2865)*
   - **Entities:** Jalen Johnson (PERSON); Kingston Flemings (GPE); CJ McCollum (ORG); The Atlanta Hawks (ORG); Quin Snyder (PERSON); McCollum (ORG)
   - **Summary:** The Atlanta Hawks face significant roster adjustments after veteran guard CJ McCollum was diagnosed with a left calf strain and sidelined indefinitely. Sitting at 8-6 in the Eastern Conference, the team will need to rely more heavily on you...
5. **Ex-UFL MVP works out with Ravens as QB search seemingly not done yet** *(Source: ClutchPoints, cos_dist=0.2942)*
   - **Entities:** MVP (ORG); Ravens (ORG); QB (GPE); Lamar Jackson (PERSON); Tyler Huntley (PERSON); rookie (PERSON); Joe Fagnano (PERSON); UFL MVP (ORG); Kedon Slovis (PERSON); 
   - **Summary:** The Baltimore Ravens are actively evaluating quarterback options ahead of their Week 9 Thursday Night Football matchup against the Jacksonville Jaguars. With starting quarterback Lamar Jackson expected to miss time due to injury and backup ...

### Cluster `2` (6,281 articles)
1. **New Tesla Purchase? Even the Base Level Model Y Is Incredible!** *(Source: CleanTechnica, cos_dist=0.2013)*
   - **Entities:** United States (GPE); CleanTechnica (ORG); EV (ORG)
   - **Summary:** The Tesla Model Y continues to dominate global automotive sales, ranking near the top of worldwide vehicle purchases. The entry-level Rear Wheel Drive variant offers competitive pricing and accessible financing options for consumers transit...
2. **Toyota finally has EVs people want to buy - Why slow down now?** *(Source: Electrek, cos_dist=0.2114)*
   - **Entities:** Toyota (ORG); the United States (GPE); Tesla (ORG); EV (ORG); Japanese (NORP)
   - **Summary:** Toyota has experienced strong sales for its updated electric SUV lineup in the United States, positioning the model among the top-selling electric vehicles behind Tesla. Despite overcoming early recall setbacks with its initial EV releases,...
3. **Affordable EV deals, Volvo EX30 update, and Tesla's latest Robotaxi crash** *(Source: Electrek, cos_dist=0.217)*
   - **Entities:** Volvo (ORG); Tesla (ORG); Robotaxi (ORG); Quick Charge (ORG); Kia (ORG); BMW (ORG); Austin (GPE); Cybercab (GPE)
   - **Summary:** The episode of Quick Charge discusses rising car ownership costs and highlights affordable electric vehicle lease deals well below the national average. It also previews upcoming entry-level EVs from Kia and BMW while examining the future o...
4. **It's Official: The All-Electric Toyota C-HR EV Really Is Coming To The US** *(Source: CleanTechnica, cos_dist=0.2183)*
   - **Entities:** The All-Electric (ORG); US (GPE); Toyota (ORG); the United States (GPE); EV (ORG); American (NORP); Tesla (PERSON); CleanTechnica (ORG)
   - **Summary:** Toyota is officially launching its all-electric C-HR crossover in the United States this year despite the ongoing loss of the federal $7,500 EV tax credit. The new zero-emission model will enter a competitive American market that already fe...
5. **Toyota's new EVs are catching on as registrations jump 225% in April** *(Source: Electrek, cos_dist=0.2194)*
   - **Entities:** Toyota (ORG); 225% (PERCENT); Woodland (GPE); Tesla (NORP); US (GPE); EV (ORG)
   - **Summary:** Toyota experienced a 225% surge in electric vehicle registrations in April, bolstered by a growing lineup that includes the bZ, C-HR, and bZ Woodland electric SUVs. The automaker sold over 10,000 units in the first quarter, outperforming se...

### Cluster `3` (10,727 articles)
1. **Deals: Galaxy Z Fold 8 + Galaxy Watch 8/Ultra 2 up to $520 off, Pixel 11 models up to $322 off, more** *(Source: 9to5Google, cos_dist=0.2538)*
   - **Entities:** 520 (MONEY); Pixel (PERSON); up to $322 (MONEY); Apple (ORG); AI (GPE)
   - **Summary:** Apple recently dedicated a major keynote presentation to artificial intelligence, utilizing the term dozens of times while detailing new software capabilities. Tech newsletters covering the announcements highlighted both the rapid integrati...
2. **Friday's Android app deals and freebies: Final Fantasy VII, Serial Cleaner, Parabellum, more** *(Source: 9to5Google, cos_dist=0.2859)*
   - **Entities:** Android (ORG); Serial Cleaner (PERSON); Foretales (GPE); Aliens (PERSON); Google Pixel 10 (ORG); Acer Chromebook (PERSON); Google AI (ORG)
   - **Summary:** A Friday lineup of Android app discounts highlights mobile games and software including Foretales, Looking for Aliens, and Serial Cleaner. In addition to software sales, price cuts are available on Google Pixel 10 Pro smartphones, Galaxy Bu...
3. **Pixelated 124: Is it time for a Nest Hub comeback?** *(Source: 9to5Google, cos_dist=0.288)*
   - **Entities:** Pixelated (ORG); Damien (PERSON); Abner (ORG); Motorola (ORG); North American (NORP); 1,600 (MONEY); Apple (ORG); HomeView (PRODUCT); Google (ORG)
   - **Summary:** Episode 124 of the Pixelated podcast features hosts Damien, Abner, and Will discussing Motorola's North American flagship return with the Signature 27 smartphone. The hosts analyze whether the $1,600 non-foldable device can succeed despite ...
4. **Reports describe two ways for Apple to make more money; only one is good** *(Source: 9to5Mac, cos_dist=0.2885)*
   - **Entities:** Apple (ORG); Services (ORG); AI (ORG); App Store (PERSON); Phil Schiller (PERSON)
   - **Summary:** Reports indicate that Apple is exploring two distinct routes to boost its Services revenue, though analysts suggest only one is advisable. The first proposal involves a privacy-centric home security and monitoring service that utilizes AI a...
5. **Apple will launch 7+ new products in October, here's what's coming** *(Source: 9to5Mac, cos_dist=0.2888)*
   - **Entities:** Apple (ORG); Apple TV 4K (ORG); A19 (ORG); HomePad (ORG); HomePod (ORG); Apple Intelligence (ORG); Siri AI (ORG); Mac (ORG); iPhone (ORG)
   - **Summary:** Apple is reportedly preparing a major hardware event for October 13, featuring significant upgrades across its smart home product lineup. Anticipated announcements include a redesigned Apple TV 4K powered by an A19 chip, a home hub touchscr...

### Cluster `4` (10,115 articles)
1. **STAT+: AI doctors are coming. Should FDA make sure they're safe?** *(Source: STAT News, cos_dist=0.2066)*
   - **Entities:** FDA (ORG); Doctronic (ORG); Utah (GPE); AI (GPE); STAT (ORG)
   - **Summary:** A health tech newsletter explores Doctronic's recent experiment in Utah utilizing artificial intelligence to renew prescriptions without clinician input. The startup's approval by Utah regulators has raised questions about whether AI-driven...
2. **STAT+: Federal regulators invite industry, researchers, and lobbyists to closed-door meetings on clinical AI** *(Source: STAT News, cos_dist=0.2121)*
   - **Entities:** AI (GPE); FDA (ORG); the Centers for Medicare (ORG); Medicaid Services (ORG); Anthropic (NORP); Microsoft AI (ORG); Amazon One Medical (ORG)
   - **Summary:** Federal health officials from the FDA and the Centers for Medicare and Medicaid Services held closed-door meetings with tech companies and lobbyists to promote clinical artificial intelligence. The "clinical AI demo day" at the FDA's headqu...
3. **STAT+: Why health AI pilots in Utah may be on a collision course with the FDA** *(Source: STAT News, cos_dist=0.2126)*
   - **Entities:** Utah (GPE); FDA (ORG); STAT (ORG); AI Prognosis (ORG); Brittany Trang (PERSON); Medicare (ORG)
   - **Summary:** STAT's AI Prognosis newsletter covers the intersection of artificial intelligence, health care, and medicine, focusing on real-world efficacy and beneficiary impacts. Authors Brittany Trang and Mario analyze FDA regulations, clinical AI use...
4. **STAT+: FDA, CMS look to collaborate with states on health AI** *(Source: STAT News, cos_dist=0.2178)*
   - **Entities:** FDA (ORG); CMS (ORG); AI (GPE); STAT's Health Tech (ORG)
   - **Summary:** Federal health agencies including the FDA and CMS are exploring collaborative efforts with state governments regarding health artificial intelligence policies. Discussions focus on regulating AI technologies and protecting medical practitio...
5. **STAT+: How can HHS drive clinical AI adoption? The industry wish list is starting to take shape** *(Source: STAT News, cos_dist=0.2253)*
   - **Entities:** HHS (ORG); AI (GPE); Epic (ORG); Oracle (PERSON); Abridge (PERSON); Aidoc (GPE); Tempus (PERSON); Doctronic (ORG); the Department of Health and Human Services' 
   - **Summary:** Major health tech companies, including Epic, Oracle, Abridge, Aidoc, Tempus, and Doctronic, have submitted specific proposals in response to the Department of Health and Human Services' request for guidance on driving clinical AI adoption. ...

### Cluster `5` (13,284 articles)
1. **Ethereum May Be Poised to Surge; NEHI Pays Investors to Wait** *(Source: ETF Trends, cos_dist=0.2112)*
   - **Entities:** May Be Poised (PERSON); Surge (PERSON); 1,600 (MONEY); Ethereum (ORG); SEC (ORG); 1.50% (PERCENT)
   - **Summary:** Ethereum has declined by over a third this year amid broader struggles across the cryptocurrency market. However, some market analysts believe digital assets have established solid support near $1,600, suggesting a potential near-term price...
2. **Only 37% of Wall Street's Money Managers Think AI Will Pay Off Within 2 Years - Half Are Still Bullish** *(Source: 24/7 Wall St, cos_dist=0.2381)*
   - **Entities:** Only 37% (PERCENT); Wall Street's (ORG); Money Managers Think (ORG); Barron (ORG); American (NORP); AI (GPE); An additional 32% (PERCENT); VIX (ORG)
   - **Summary:** A recent Barron's survey of 81 professional Wall Street investors reveals a disconnect between overall stock market optimism and skepticism regarding artificial intelligence investments. While half of the surveyed money managers remain bull...
3. **AI Investment Boom Sucks Up Hoarded Cash from Stock Market Investors & Companies, Sprays it into the Real Economy** *(Source: Wolf Street, cos_dist=0.2475)*
   - **Entities:** AI Investment Boom Sucks Up Hoarded Cash (ORG); Stock Market Investors & Companies (ORG); AI (GPE); billions of dollars (MONEY); OpenAI (GPE); close to $200 bil
   - **Summary:** The AI investment boom is driving massive corporate share sales and mega-IPOs that absorb billions of dollars from investors. Companies like SpaceX, Anthropic, and OpenAI are expected to raise close to $200 billion through these equity offe...
4. **Stock Market Today: Nasdaq-100 Sinks 1% as Nvidia Faces Its First Earnings Without Jensen Huang** *(Source: 24/7 Wall St, cos_dist=0.2529)*
   - **Entities:** 1% (PERCENT); Nvidia Faces Its First Earnings Without (ORG); Jensen Huang (PERSON); Nasdaq-100 (ORG); 1 percent (PERCENT); Nvidia (GPE); Jensen Huang's (PERSON)
   - **Summary:** Wall Street experienced a downturn prior to the opening bell, with the Nasdaq-100 sinking 1 percent amid broader tech valuation pressures. Investor anxiety heightened ahead of Nvidia's upcoming earnings report, marking the company's first s...
5. **The Government's $37 Billion Intel Round Trip Is a Warning for Anyone Who Still Holds the Stock** *(Source: 24/7 Wall St, cos_dist=0.2542)*
   - **Entities:** Government (ORG); $37 Billion (MONEY); U.S. (GPE); Intel (ORG); roughly $61 billion (MONEY); about $24 billion (MONEY); Trump (PERSON); multi-billion-dollar (MO
   - **Summary:** The U.S. government experienced a dramatic valuation swing on its 433.3 million Intel shares, dropping from roughly $61 billion in June to about $24 billion recently. President Trump originally negotiated the multi-billion-dollar stake in A...

### Cluster `6` (8,241 articles)
1. **Solar Power Leaps Key Cost Barrier As Coal And Gas Sidelined (Shocker!)** *(Source: CleanTechnica, cos_dist=0.1972)*
   - **Entities:** Solar Power Leaps Key Cost Barrier As (ORG); the Climate Vulnerable Forum (ORG); U.S. (GPE)
   - **Summary:** A new international study indicates that combined solar power and energy storage systems have surpassed fossil fuels in affordability across member nations of the Climate Vulnerable Forum. Despite U.S. federal policies promoting fossil ener...
2. **The POWER Interview: Companies Remain Committed to Sustainability Targets** *(Source: Power Magazine, cos_dist=0.2168)*
   - **Entities:** The POWER Interview: Companies Remain Committed (ORG); Trump (PERSON); the United States (GPE); EIA (ORG); U.S. (GPE); China (GPE); Europe (LOC)
   - **Summary:** Despite political pushback from the Trump administration, renewable energy continues to grow globally and across the United States. Data from the EIA indicates that solar and wind power generated a significant portion of U.S. electricity du...
3. **Solar and storage are central to Trump energy priorities** *(Source: PV Magazine USA, cos_dist=0.2356)*
   - **Entities:** Solar (ORG); The Solar Energy Industries Association (ORG); U.S. (GPE); Trump (PERSON)
   - **Summary:** The Solar Energy Industries Association emphasizes that affordable solar and battery storage are critical for meeting soaring U.S. electricity demand and achieving the Trump administration's energy goals. As the lowest-cost and fastest-to-d...
4. **Elected Officials Reject The Trump Administration's Attacks On Solar** *(Source: CleanTechnica, cos_dist=0.2386)*
   - **Entities:** Elected Officials Reject The Trump Administration's (ORG); Solar (ORG); the United States (GPE)
   - **Summary:** Despite federal policy headwinds and administrative challenges, the United States solar industry installed nearly 18 gigawatts of new capacity in the first half of 2025. Renewable energy advocates emphasize that transitioning to carbon-neut...
5. **The messy middle of C&I solar** *(Source: PV Magazine USA, cos_dist=0.2403)*
   - **Entities:** C&I (ORG); U.S. (GPE); USA (GPE)
   - **Summary:** The U.S. commercial and industrial solar and energy storage sector is navigating a complex period characterized by supply chain volatility, shifting fire codes, and evolving financing landscapes. Industry experts discussed these challenges ...

