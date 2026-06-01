"""Downloads a focused set of Wikipedia articles and saves them to
data/corpus.json. Run once: `python src/download_corpus.py`.

Domain choice: the history and science of space exploration. It is a
non-trivial corpus (interlinked people, missions, spacecraft, dates) where
naive keyword search fails but semantic retrieval shines — e.g. "the first
person to walk on the moon" never literally appears next to "Neil Armstrong"
in a way keyword match would catch. ~60 articles, well over the 50 minimum.
"""
import json

import wikipediaapi

from config import CORPUS_FILE, DATA_DIR

# Seed articles. wikipedia-api also lets us expand via links, but an explicit
# curated list keeps the corpus focused and reproducible across runs.
SEED_TITLES = [
    "Space exploration", "Apollo program", "Apollo 11", "Neil Armstrong",
    "Buzz Aldrin", "Saturn V", "Sputnik 1", "Yuri Gagarin", "Vostok 1",
    "International Space Station", "Hubble Space Telescope", "Voyager 1",
    "Voyager 2", "Mars rover", "Curiosity (rover)", "Perseverance (rover)",
    "SpaceX", "Falcon 9", "Falcon Heavy", "Starship", "NASA",
    "European Space Agency", "Roscosmos", "Space Shuttle",
    "Space Shuttle Challenger disaster", "Space Shuttle Columbia disaster",
    "James Webb Space Telescope", "Kepler space telescope", "Cassini-Huygens",
    "New Horizons", "Pluto", "Mars", "Jupiter", "Saturn",
    "Voyager program", "Gemini program", "Mercury program (NASA)",
    "Skylab", "Mir", "Tiangong space station", "Chang'e program",
    "Artemis program", "Artemis 1", "Rocket", "Orbital spaceflight",
    "Geostationary orbit", "Low Earth orbit", "Escape velocity",
    "Rocket engine", "Liquid-propellant rocket", "Ion thruster",
    "Astronaut", "Cosmonaut", "Extravehicular activity", "Spacesuit",
    "Kennedy Space Center", "Baikonur Cosmodrome", "Gravity assist",
    "Orbital mechanics", "Tsiolkovsky rocket equation",
]


def main():
    wiki = wikipediaapi.Wikipedia(
        user_agent="rag-intern-task/1.0 (educational project)",
        language="en",
    )
    DATA_DIR.mkdir(exist_ok=True)

    corpus = []
    for title in SEED_TITLES:
        page = wiki.page(title)
        if not page.exists():
            print(f"  [skip] not found: {title}")
            continue
        corpus.append({
            "title": page.title,
            "url": page.fullurl,
            "text": page.text,
        })
        print(f"  [ok]   {page.title} ({len(page.text)} chars)")

    with open(CORPUS_FILE, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(corpus)} articles to {CORPUS_FILE}")


if __name__ == "__main__":
    main()
