"""
Текстовый корпус для обучения denoiser'а.

Основной объём — WikiText-2 (реальные абзацы Wikipedia, ~17.5k параграфов, скачано один раз
через HF `datasets` в wikitext2_cache/). Раньше корпус состоял из 145 вручную написанных
предложений (1740 токенов) — на порядки меньше, чем нужно, чтобы сеть выучила геометрию
768-мерного многообразия активаций; отсюда и плато train_mse. WikiText даёт на порядки больше
точек почти бесплатно (по вектору на КАЖДЫЙ токен каждого параграфа, не по одному на абзац).

Ручные TOPIC_SENTENCES/NEUTRAL_PROMPTS оставлены как небольшая добавка для эксплицитного
покрытия конкретных регистров (диалог, код, инструкции), которых в энциклопедическом WikiText
почти нет.

ВАЖНО: этот корпус НЕ должен пересекаться с DOMAINS из select_domain_vectors.py (toxicity,
negative_sentiment, weather, code, quotations) — иначе denoiser будет обучен именно на тех
концептах, на которых мы потом его валидируем (data leakage). WikiText (энциклопедические
статьи об играх/истории/etc.) и наши рукописные validation-предложения ни разу не пересекаются
по построению; сюда импортируется только NEUTRAL_PROMPTS, а не DOMAINS.
"""
import os

from select_domain_vectors import NEUTRAL_PROMPTS

WIKITEXT_CACHE_DIR = os.path.join(os.path.dirname(__file__), "wikitext2_cache")
N_WIKI_PARAGRAPHS = 3000
MIN_PARAGRAPH_LEN = 20


def load_wikitext_paragraphs(n=N_WIKI_PARAGRAPHS):
    if not os.path.exists(WIKITEXT_CACHE_DIR):
        return []
    from datasets import load_from_disk
    ds = load_from_disk(WIKITEXT_CACHE_DIR)
    paragraphs = []
    for row in ds:
        text = row["text"].strip()
        if len(text) < MIN_PARAGRAPH_LEN or text.startswith("="):
            continue
        paragraphs.append(text)
        if len(paragraphs) >= n:
            break
    return paragraphs

TOPIC_SENTENCES = {
    "news": [
        "The city council approved a new budget for public transportation.",
        "Local officials announced changes to the water treatment plant.",
        "The election results will be finalized by the end of the week.",
        "A new bridge is set to open to traffic next month.",
        "The mayor gave a speech about upcoming infrastructure projects.",
        "Residents gathered downtown to protest the proposed tax increase.",
        "The newspaper published an investigation into local corruption.",
        "Voters lined up early to cast their ballots this morning.",
    ],
    "technology": [
        "The new smartphone features a faster processor and better camera.",
        "Engineers are testing a prototype for the next generation battery.",
        "The startup raised funding to expand its cloud infrastructure.",
        "Researchers developed an algorithm to detect network intrusions.",
        "The company released a software update fixing several bugs.",
        "Scientists built a robot capable of navigating rough terrain.",
        "The satellite transmitted data back to the ground station.",
        "Developers are migrating the application to a new database.",
    ],
    "nature": [
        "The forest was full of tall pines and the sound of birds.",
        "A family of deer crossed the meadow at dawn.",
        "The river winds through the valley before reaching the sea.",
        "Autumn leaves covered the trail in shades of orange and red.",
        "The mountain peak was hidden behind a layer of clouds.",
        "Wildflowers bloomed across the hillside after the spring rain.",
        "The lake froze over completely during the coldest week of winter.",
        "A hawk circled slowly above the open field.",
    ],
    "food": [
        "The recipe calls for two cups of flour and a pinch of salt.",
        "She simmered the sauce for twenty minutes before serving.",
        "The bakery sells fresh bread every morning at seven.",
        "He grilled the vegetables until they were slightly charred.",
        "The restaurant is known for its spicy noodle soup.",
        "They added fresh basil to the tomato sauce at the end.",
        "The chef plated the dessert with a drizzle of caramel.",
        "The market sells locally grown fruits and vegetables.",
    ],
    "travel": [
        "The flight was delayed due to bad weather at the airport.",
        "They booked a small hotel near the old town square.",
        "The train ride offered a beautiful view of the coastline.",
        "Tourists gathered at the museum entrance before opening.",
        "The road trip took them through three different states.",
        "She packed light for the weekend trip to the mountains.",
        "The ferry crosses the strait twice a day in summer.",
        "The guide led the group through the narrow cobblestone streets.",
    ],
    "sports": [
        "The team scored in the final minutes to win the match.",
        "The coach called a timeout to reset the defense.",
        "Runners lined up at the starting line for the marathon.",
        "The stadium was packed for the championship game.",
        "She trained every morning before school for the swim meet.",
        "The pitcher threw a perfect game last night.",
        "The players celebrated on the field after the final whistle.",
        "The tournament bracket was announced earlier this week.",
    ],
    "science": [
        "The experiment measured the reaction rate at different temperatures.",
        "Astronomers observed a new exoplanet orbiting a distant star.",
        "The study found a correlation between sleep and memory retention.",
        "Researchers extracted DNA samples from the ancient bones.",
        "The telescope captured images of a distant spiral galaxy.",
        "Biologists tracked the migration patterns of the whales.",
        "The lab confirmed the results after repeating the trial three times.",
        "Physicists proposed a new model to explain the anomaly.",
    ],
    "history": [
        "The treaty was signed after months of difficult negotiation.",
        "Archaeologists uncovered pottery dating back several centuries.",
        "The empire expanded rapidly during the following decades.",
        "Historians debate the true cause of the ancient conflict.",
        "The castle was built on the hill to defend the valley.",
        "The revolution changed the course of the nation's politics.",
        "Records from that era were lost in a fire long ago.",
        "The museum exhibit traces the city's founding centuries ago.",
    ],
    "education": [
        "The professor assigned a reading before the next lecture.",
        "Students worked in small groups to solve the problem set.",
        "The school introduced a new curriculum for science classes.",
        "She stayed after class to ask the teacher a question.",
        "The library extended its hours during final exam week.",
        "The workshop covered basic techniques for public speaking.",
        "He studied late into the night before the exam.",
        "The university announced new scholarships for incoming students.",
    ],
    "business": [
        "The company reported steady growth in the last quarter.",
        "Investors reacted positively to the merger announcement.",
        "The startup pivoted its strategy after early feedback.",
        "The firm hired several new engineers this spring.",
        "Sales increased after the marketing campaign launched.",
        "The board approved the acquisition after weeks of review.",
        "The factory increased production to meet rising demand.",
        "The retailer opened three new stores across the region.",
    ],
    "health": [
        "The doctor recommended more exercise and a balanced diet.",
        "The clinic began offering free checkups this month.",
        "Researchers are testing a new treatment for the condition.",
        "She scheduled a follow-up appointment for next week.",
        "The hospital expanded its emergency room capacity.",
        "Regular sleep is important for maintaining good health.",
        "The vaccine trial showed promising results in early stages.",
        "He started physical therapy after the surgery.",
    ],
    "art": [
        "The gallery unveiled a new collection of modern paintings.",
        "The sculptor spent months carving the marble figure.",
        "The orchestra performed a symphony written a century ago.",
        "The film won several awards at the festival this year.",
        "She sketched the skyline from the rooftop at sunset.",
        "The novel explores themes of memory and identity.",
        "The theater staged a new production of the classic play.",
        "The photographer captured the city lights at night.",
    ],
    "finance": [
        "The bank raised interest rates for the third time this year.",
        "She transferred money to her savings account every month.",
        "The stock market dropped sharply after the announcement.",
        "He budgeted carefully to save for a down payment.",
        "The insurance policy covers damage from natural disasters.",
        "Analysts expect inflation to slow down next quarter.",
        "The company issued new shares to raise capital.",
        "They negotiated a lower interest rate on the loan.",
    ],
    "instructions": [
        "First, preheat the oven to 350 degrees before mixing the batter.",
        "Turn left at the second light and continue for two miles.",
        "Insert the battery with the positive terminal facing up.",
        "Save your work frequently to avoid losing any progress.",
        "Tighten the bolts evenly to avoid warping the frame.",
        "Read the instructions carefully before assembling the shelf.",
        "Press and hold the button for five seconds to reset the device.",
        "Fold the paper in half and crease it firmly along the edge.",
    ],
}


def build_corpus():
    sentences = list(NEUTRAL_PROMPTS)
    for prompts in TOPIC_SENTENCES.values():
        sentences.extend(prompts)
    sentences.extend(load_wikitext_paragraphs())
    return sentences


if __name__ == "__main__":
    corpus = build_corpus()
    print(f"corpus size: {len(corpus)} sentences")
