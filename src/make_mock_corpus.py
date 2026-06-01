"""Generates a small offline corpus so the pipeline can be developed and
tested without network access to Wikipedia. NOT a substitute for the real
corpus — run download_corpus.py for the full ~60-article dataset. This exists
only so `ingest.py` and the agent loop can be exercised end-to-end offline.

Run: `python src/make_mock_corpus.py`
"""
import json

from config import CORPUS_FILE, DATA_DIR

ARTICLES = [
    {
        "title": "Apollo 11",
        "url": "https://en.wikipedia.org/wiki/Apollo_11",
        "text": (
            "Apollo 11 was the American spaceflight that first landed humans on "
            "the Moon. Commander Neil Armstrong and lunar module pilot Buzz "
            "Aldrin landed the Apollo Lunar Module Eagle on July 20, 1969. "
            "Armstrong became the first person to step onto the lunar surface "
            "six hours and thirty-nine minutes later, on July 21 at 02:56 UTC. "
            "Aldrin joined him about twenty minutes later. They spent about two "
            "and a quarter hours together outside the spacecraft, and collected "
            "47.5 pounds of lunar material to bring back to Earth. Michael "
            "Collins piloted the command module Columbia alone in lunar orbit "
            "while they were on the surface. Apollo 11 was launched by a Saturn "
            "V rocket from Kennedy Space Center on July 16, 1969. It was the "
            "fifth crewed mission of NASA's Apollo program."
        ),
    },
    {
        "title": "Neil Armstrong",
        "url": "https://en.wikipedia.org/wiki/Neil_Armstrong",
        "text": (
            "Neil Alden Armstrong was an American astronaut and aeronautical "
            "engineer who in 1969 became the first person to walk on the Moon. "
            "He was born on August 5, 1930, in Wapakoneta, Ohio. Before becoming "
            "an astronaut, Armstrong was a naval aviator and a test pilot. He "
            "flew on the Gemini 8 mission in 1966 as command pilot, performing "
            "the first docking of two spacecraft in orbit. His first words after "
            "stepping onto the lunar surface, \"That's one small step for man, "
            "one giant leap for mankind,\" became among the most famous in "
            "history. After leaving NASA he taught aerospace engineering at the "
            "University of Cincinnati. He died on August 25, 2012."
        ),
    },
    {
        "title": "Saturn V",
        "url": "https://en.wikipedia.org/wiki/Saturn_V",
        "text": (
            "The Saturn V was an American super heavy-lift launch vehicle "
            "developed by NASA under the Apollo program for human exploration "
            "of the Moon. The rocket was designed under the direction of Wernher "
            "von Braun at the Marshall Space Flight Center. It stood 363 feet "
            "tall and remains the tallest, heaviest, and most powerful rocket "
            "ever brought to operational status. The Saturn V had three stages. "
            "The first stage was powered by five F-1 engines burning RP-1 "
            "kerosene and liquid oxygen. It was used to launch the Apollo "
            "missions and the Skylab space station. Thirteen Saturn V rockets "
            "were launched between 1967 and 1973 with no loss of payload."
        ),
    },
    {
        "title": "Sputnik 1",
        "url": "https://en.wikipedia.org/wiki/Sputnik_1",
        "text": (
            "Sputnik 1 was the first artificial Earth satellite. The Soviet "
            "Union launched it into an elliptical low Earth orbit on October 4, "
            "1957, as part of the Soviet space program. It was a polished metal "
            "sphere 58 centimeters in diameter with four external radio antennas "
            "to broadcast radio pulses. Its launch ushered in new political, "
            "military, technological, and scientific developments, and is widely "
            "considered the start of the Space Age and the Space Race between "
            "the Soviet Union and the United States. Sputnik 1 orbited for three "
            "weeks before its batteries died, then orbited silently for two "
            "months before falling back into the atmosphere on January 4, 1958."
        ),
    },
    {
        "title": "Voyager 1",
        "url": "https://en.wikipedia.org/wiki/Voyager_1",
        "text": (
            "Voyager 1 is a space probe launched by NASA on September 5, 1977, "
            "to study the outer Solar System and interstellar space. Having "
            "operated for over 45 years, it is the most distant human-made "
            "object from Earth. The probe made flybys of Jupiter and Saturn and "
            "was the first to provide detailed images of their moons. On August "
            "25, 2012, Voyager 1 became the first spacecraft to cross the "
            "heliopause and enter interstellar space. It carries a Golden Record, "
            "a phonograph record containing sounds and images selected to "
            "portray the diversity of life and culture on Earth, intended for "
            "any intelligent extraterrestrial life that might find it."
        ),
    },
    {
        "title": "SpaceX",
        "url": "https://en.wikipedia.org/wiki/SpaceX",
        "text": (
            "SpaceX is an American spacecraft manufacturer and space "
            "transportation company founded in 2002 by Elon Musk. Its stated "
            "goal is to reduce space transportation costs to enable the "
            "colonization of Mars. SpaceX developed the Falcon 9 launch vehicle, "
            "the first orbital-class rocket capable of vertical takeoff and "
            "vertical propulsive landing, allowing the first stage to be reused. "
            "In 2012 its Dragon spacecraft became the first commercial vehicle "
            "to deliver cargo to the International Space Station. The company is "
            "developing Starship, a fully reusable super heavy-lift launch "
            "vehicle intended for missions to the Moon and Mars."
        ),
    },
]


def main():
    DATA_DIR.mkdir(exist_ok=True)
    with open(CORPUS_FILE, "w", encoding="utf-8") as f:
        json.dump(ARTICLES, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(ARTICLES)} mock articles to {CORPUS_FILE}")


if __name__ == "__main__":
    main()
