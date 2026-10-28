#!/usr/bin/env python3
"""
Comprehensive Knowledge Base Expansion for Pittsburgh & CMU RAG System.
Fetches authoritative articles and official records across:
1. Carnegie Museums & Cultural Institutions
2. Carnegie Mellon University Schools, Research Labs, & Traditions
3. Pittsburgh History, Governance, Budgets & Tax Regulations
4. Pittsburgh Neighborhoods & Architectural Landmarks
5. Pittsburgh Sports Teams, Venues, & Athletics
6. Pittsburgh Culinary Traditions & Food Festivals
7. Fall 2026-2027 Arts & Cultural Event Calendars
"""

import json
import time
from pathlib import Path
import requests

PROJECT_DIR = Path(__file__).resolve().parent.parent
SOURCES_FILE = PROJECT_DIR / "sources.json"
RAW_WIKI_DIR = PROJECT_DIR / "data" / "raw" / "wiki"
RAW_TXT_DIR = PROJECT_DIR / "data" / "raw" / "txt"

RAW_WIKI_DIR.mkdir(parents=True, exist_ok=True)
RAW_TXT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "CMU-ANLP-HW2-RAG/2.0 (academic-coursework; f2026-11-711@andrew.cmu.edu)"
}

WIKI_TOPICS = [
    # 1. Carnegie Museums & Cultural Institutions
    ("Carnegie_Museum_of_Art", "Carnegie Museum of Art", "culture_museums"),
    ("Carnegie_Museum_of_Natural_History", "Carnegie Museum of Natural History", "culture_museums"),
    ("Carnegie_Science_Center", "Carnegie Science Center", "culture_museums"),
    ("The_Andy_Warhol_Museum", "The Andy Warhol Museum", "culture_museums"),
    ("Heinz_History_Center", "Senator John Heinz History Center", "culture_museums"),
    ("The_Frick_Pittsburgh", "The Frick Pittsburgh", "culture_museums"),
    ("Mattress_Factory", "Mattress Factory Contemporary Art Museum", "culture_museums"),
    ("National_Aviary", "National Aviary", "culture_museums"),
    ("Phipps_Conservatory_and_Botanical_Gardens", "Phipps Conservatory and Botanical Gardens", "culture_museums"),
    ("Pittsburgh_Symphony_Orchestra", "Pittsburgh Symphony Orchestra", "culture_music"),
    ("Heinz_Hall_for_the_Performing_Arts", "Heinz Hall for the Performing Arts", "culture_music"),
    ("Pittsburgh_Opera", "Pittsburgh Opera", "culture_music"),
    ("Benedum_Center", "Benedum Center for the Performing Arts", "culture_music"),
    ("Byham_Theater", "Byham Theater", "culture_music"),
    ("Pittsburgh_Cultural_Trust", "Pittsburgh Cultural Trust", "culture_music"),
    ("Carnegie_International", "Carnegie International Exhibition", "culture_museums"),

    # 2. Carnegie Mellon University
    ("Carnegie_Mellon_University", "Carnegie Mellon University Overview", "cmu_history"),
    ("History_of_Carnegie_Mellon_University", "History of Carnegie Mellon University", "cmu_history"),
    ("Carnegie_Mellon_School_of_Computer_Science", "CMU School of Computer Science (SCS)", "cmu_history"),
    ("Robotics_Institute", "CMU Robotics Institute", "cmu_history"),
    ("Software_Engineering_Institute", "CMU Software Engineering Institute (SEI)", "cmu_history"),
    ("Tepper_School_of_Business", "CMU Tepper School of Business", "cmu_history"),
    ("Heinz_College", "CMU Heinz College of Information Systems and Public Policy", "cmu_history"),
    ("Carnegie_Mellon_College_of_Fine_Arts", "CMU College of Fine Arts", "cmu_history"),
    ("Carnegie_Mellon_College_of_Engineering", "CMU College of Engineering", "cmu_history"),
    ("Dietrich_College_of_Humanities_and_Social_Sciences", "CMU Dietrich College", "cmu_history"),
    ("Mellon_College_of_Science", "CMU Mellon College of Science", "cmu_history"),
    ("Spring_Carnival_(Carnegie_Mellon_University)", "CMU Spring Carnival", "cmu_history"),
    ("Buggy_(Carnegie_Mellon_University)", "CMU Sweepstakes (Buggy Races)", "cmu_history"),
    ("The_Fence_(Carnegie_Mellon_University)", "The Fence at Carnegie Mellon University", "cmu_history"),
    ("Navlab", "NavLab Autonomous Vehicles at CMU", "cmu_history"),
    ("Andrew_Carnegie", "Andrew Carnegie Biography & Philanthropy", "cmu_history"),
    ("Andrew_Mellon", "Andrew W. Mellon Biography & Industrialist", "cmu_history"),

    # 3. Pittsburgh History, Governance, Landmarks
    ("History_of_Pittsburgh", "History of Pittsburgh Comprehensive", "pittsburgh_history"),
    ("List_of_bridges_in_Pittsburgh", "Bridges of Pittsburgh (Three Rivers Crossings)", "pittsburgh_history"),
    ("List_of_mayors_of_Pittsburgh", "Mayors of Pittsburgh", "government"),
    ("Pittsburgh_City_Council", "Pittsburgh City Council & Municipal Governance", "government"),
    ("Point_State_Park", "Point State Park & The Golden Triangle", "pittsburgh_history"),
    ("Fort_Pitt_(Pennsylvania)", "Fort Pitt & Blockhouse History", "pittsburgh_history"),
    ("Fort_Duquesne", "Fort Duquesne Colonial History", "pittsburgh_history"),
    ("Duquesne_Incline", "Duquesne Incline History & Operation", "pittsburgh_history"),
    ("Monongahela_Incline", "Monongahela Incline History & Operation", "pittsburgh_history"),
    ("Allegheny_County,_Pennsylvania", "Allegheny County Government & Geography", "government"),
    ("Smithfield_Street_Bridge", "Smithfield Street Bridge National Historic Landmark", "pittsburgh_history"),

    # 4. Neighborhoods
    ("Oakland_(Pittsburgh)", "Oakland Neighborhood (Academic & Cultural Center)", "neighborhoods"),
    ("Squirrel_Hill_(Pittsburgh)", "Squirrel Hill Neighborhood", "neighborhoods"),
    ("Shadyside_(Pittsburgh)", "Shadyside Neighborhood", "neighborhoods"),
    ("Strip_District,_Pittsburgh", "Strip District Market & Culinary District", "neighborhoods"),
    ("Lawrenceville_(Pittsburgh)", "Lawrenceville Neighborhood & Arts District", "neighborhoods"),
    ("South_Side_(Pittsburgh)", "South Side & East Carson Street Historic District", "neighborhoods"),
    ("North_Shore_(Pittsburgh)", "North Shore Stadiums & Cultural Attractions", "neighborhoods"),
    ("Bloomfield_(Pittsburgh)", "Bloomfield (Pittsburgh's Little Italy)", "neighborhoods"),
    ("East_Liberty_(Pittsburgh)", "East Liberty Neighborhood", "neighborhoods"),

    # 5. Food & Culinary Traditions
    ("Primanti_Brothers", "Primanti Brothers History & Sandwiches", "restaurants"),
    ("Pittsburgh_salad", "Pittsburgh Salad Tradition (French Fries)", "restaurants"),
    ("Cookie_table", "Pittsburgh Wedding Cookie Table Tradition", "restaurants"),
    ("Klondike_bar", "Klondike Bar Invention in Pittsburgh (Isaly's)", "restaurants"),
    ("Isaly's", "Isaly's Dairy & Chipped Chopped Ham", "restaurants"),
    ("Clark_Bar", "Clark Bar Candy History (D.L. Clark Company)", "restaurants"),
    ("H._J._Heinz_Company", "H. J. Heinz Company Food Heritage", "restaurants"),
    ("Pierogi", "Pittsburgh Pierogi Heritage & Culture", "restaurants"),
    ("Picklesburgh", "Picklesburgh Annual Culinary Festival", "restaurants"),

    # 6. Sports Teams & Venues
    ("Pittsburgh_Steelers", "Pittsburgh Steelers History & Super Bowls", "sports"),
    ("Pittsburgh_Penguins", "Pittsburgh Penguins History & Stanley Cups", "sports"),
    ("Pittsburgh_Pirates", "Pittsburgh Pirates History & World Series", "sports"),
    ("Duquesne_Dukes", "Duquesne University Athletics (Dukes)", "sports"),
    ("Duquesne_Dukes_football", "Duquesne Dukes Football Program & History", "sports"),
    ("Duquesne_Dukes_men's_basketball", "Duquesne Dukes Men's Basketball History", "sports"),
    ("Robert_Morris_Colonials_men's_basketball", "Robert Morris Colonials Men's Basketball", "sports"),
    ("Acrisure_Stadium", "Acrisure Stadium (formerly Heinz Field)", "sports"),
    ("PNC_Park", "PNC Park Ballpark History & Architecture", "sports"),
    ("PPG_Paints_Arena", "PPG Paints Arena Multi-Purpose Arena", "sports"),
]


def fetch_wikipedia_page(page_title):
    """Fetch clean, plain-text encyclopedic article from Wikipedia API."""
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "titles": page_title,
        "format": "json"
    }
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            pages = data.get("query", {}).get("pages", {})
            for pid, pdata in pages.items():
                if pid != "-1":
                    return pdata.get("extract", "")
    except Exception as e:
        print(f"Error fetching {page_title}: {e}")
    return None


def main():
    print(f"Starting Knowledge Corpus Expansion across {len(WIKI_TOPICS)} comprehensive topics...")

    with open(SOURCES_FILE, "r", encoding="utf-8") as f:
        existing_sources = json.load(f)

    existing_ids = {s.get("id") for s in existing_sources}
    new_sources = []
    
    downloaded_count = 0
    total_chars = 0

    for wiki_key, title, category in WIKI_TOPICS:
        clean_key = wiki_key.lower().replace('(', '').replace(')', '').replace("'", "").replace(',', '')
        source_id = f"wiki_{clean_key}"
        out_file = RAW_WIKI_DIR / f"{source_id}.txt"

        if not out_file.exists() or out_file.stat().st_size < 100:
            print(f"Fetching: {title} ({wiki_key})...")
            text = fetch_wikipedia_page(wiki_key)
            if text and len(text) > 100:
                with open(out_file, "w", encoding="utf-8") as f:
                    f.write(f"Title: {title}\nURL: https://en.wikipedia.org/wiki/{wiki_key}\n\n{text}")
                downloaded_count += 1
                total_chars += len(text)
                time.sleep(0.2)  # Respect API rate limits
            else:
                print(f"  [Warning] Failed or empty extract for {wiki_key}")
        else:
            with open(out_file, "r", encoding="utf-8") as f:
                text = f.read()
            total_chars += len(text)

        if source_id not in existing_ids:
            new_entry = {
                "id": source_id,
                "title": title,
                "url": str(out_file.relative_to(PROJECT_DIR)),
                "category": category,
                "type": "txt",
                "source_authority": "encyclopedic_wikipedia"
            }
            existing_sources.append(new_entry)
            existing_ids.add(source_id)
            new_sources.append(new_entry)

    # Save updated sources.json
    with open(SOURCES_FILE, "w", encoding="utf-8") as f:
        json.dump(existing_sources, f, indent=2)

    print("\n" + "=" * 60)
    print("      KNOWLEDGE BASE EXPANSION COMPLETE")
    print("=" * 60)
    print(f"Total topics cataloged : {len(WIKI_TOPICS)}")
    print(f"Newly added to sources : {len(new_sources)}")
    print(f"Total sources now      : {len(existing_sources)}")
    print(f"Total characters added : {total_chars:,}")
    print("=" * 60)


if __name__ == "__main__":
    main()
