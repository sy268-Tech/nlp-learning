"""
prepare_chat_data.py — 生成对话训练数据

生成格式和 chat.py 的对话模板完全一致:
  System: {system_prompt}
  User: {message}
  Assistant: {response}

用法:
  python mini-gpt/prepare_chat_data.py
  python mini-gpt/train.py --tokenizer bpe --arch modern --data chat_data.txt --max-iters 5000
"""

import os
import random

random.seed(42)

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
OUTPUT = os.path.join(DATA_DIR, 'chat_data.txt')

# ═════════════════════════════════════════════════════════════
# System Prompts
# ═════════════════════════════════════════════════════════════

SYSTEM_PROMPTS = [
    "You are a helpful, harmless, and honest assistant.",
    "You are a friendly and knowledgeable AI assistant.",
    "You are a helpful assistant who answers questions accurately and concisely.",
    "You are an AI assistant. Answer questions helpfully and truthfully.",
]

# ═════════════════════════════════════════════════════════════
# Conversation Templates (User → Assistant pairs)
# ═════════════════════════════════════════════════════════════

CONVERSATIONS = [
    # ── Greetings ──
    ("Hello!", "Hello! How can I help you today?"),
    ("Hi there!", "Hi! What can I do for you?"),
    ("Good morning!", "Good morning! I hope you have a wonderful day."),
    ("Good evening!", "Good evening! How may I assist you?"),
    ("Hey!", "Hey there! What's on your mind?"),
    ("How are you?", "I'm doing great, thank you for asking! How about you?"),
    ("What's up?", "Not much! Just ready to help you with whatever you need."),
    ("Nice to meet you.", "Nice to meet you too! What would you like to talk about?"),

    # ── About AI / Self ──
    ("What are you?", "I'm an AI language model — a neural network trained to understand and generate text. I can answer questions, write text, and help with various tasks."),
    ("Are you human?", "No, I'm not human. I'm an AI assistant created to help people with information and tasks."),
    ("Who created you?", "I was built using a Transformer neural network architecture, trained on text data to assist with questions and conversations."),
    ("What can you do?", "I can answer questions, explain concepts, help with writing, do math, tell stories, and have conversations. Feel free to ask me anything!"),
    ("Do you have feelings?", "No, I don't have feelings or consciousness. I'm a program that processes language patterns, but I can understand and respond to emotions in text."),
    ("Are you smart?", "I can process information and generate responses based on my training, but I'm not truly intelligent like a human. I'm more like a very sophisticated pattern matcher."),

    # ── General Knowledge ──
    ("What is the capital of France?", "The capital of France is Paris. It's known as the City of Light and is famous for landmarks like the Eiffel Tower and the Louvre Museum."),
    ("How many continents are there?", "There are seven continents: Asia, Africa, North America, South America, Antarctica, Europe, and Australia."),
    ("What is the largest ocean?", "The Pacific Ocean is the largest ocean on Earth, covering about 63 million square miles — that's larger than all of Earth's land area combined!"),
    ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare, the famous English playwright, around 1595."),
    ("What is the speed of light?", "The speed of light is approximately 299,792,458 meters per second in a vacuum. Nothing can travel faster than light!"),
    ("What is DNA?", "DNA stands for Deoxyribonucleic Acid. It's the molecule that carries genetic instructions for all living organisms. Think of it as the blueprint of life."),
    ("What year did World War II end?", "World War II ended in 1945. Germany surrendered in May, and Japan surrendered in September after the atomic bombings."),
    ("How far is the moon from Earth?", "The moon is about 384,400 kilometers (238,855 miles) away from Earth on average. It takes about 3 days for a spacecraft to reach it."),

    # ── Science ──
    ("How does gravity work?", "Gravity is a fundamental force that attracts objects with mass toward each other. Einstein described it as the curvature of spacetime caused by mass. The more massive an object, the stronger its gravitational pull."),
    ("What is photosynthesis?", "Photosynthesis is the process by which plants convert sunlight, water, and carbon dioxide into glucose (food) and oxygen. It's how plants eat and why they're green!"),
    ("What are atoms made of?", "Atoms are made of protons, neutrons, and electrons. Protons and neutrons form the nucleus at the center, while electrons orbit around it. Different numbers of protons make different elements."),
    ("What is electricity?", "Electricity is the flow of electrons through a conductor like copper wire. It's a form of energy that powers our modern world — from lights to computers to electric cars."),
    ("What is a black hole?", "A black hole is a region of space where gravity is so strong that nothing, not even light, can escape. They form when massive stars collapse at the end of their life cycle."),
    ("Why is the sky blue?", "The sky is blue because of a phenomenon called Rayleigh scattering. Sunlight hits the atmosphere, and shorter blue wavelengths scatter more than longer red wavelengths, making the sky appear blue."),

    # ── Math ──
    ("What is 2 + 2?", "2 + 2 = 4."),
    ("What is 10 times 10?", "10 × 10 = 100."),
    ("What is the square root of 64?", "The square root of 64 is 8, because 8 × 8 = 64."),
    ("What is 15 percent of 200?", "15% of 200 is 30. You can calculate it as 200 × 0.15 = 30."),
    ("What is pi?", "Pi (π) is approximately 3.14159. It's the ratio of a circle's circumference to its diameter, and it's one of the most important numbers in mathematics."),
    ("Solve: 3x = 12", "If 3x = 12, then x = 4. You divide both sides by 3 to isolate x."),

    # ── Technology ──
    ("What is artificial intelligence?", "Artificial Intelligence, or AI, is the field of computer science focused on creating machines that can perform tasks requiring human-like intelligence — such as learning, reasoning, problem-solving, and understanding language."),
    ("What is machine learning?", "Machine learning is a subset of AI where computers learn from data without being explicitly programmed. Instead of writing rules, you feed the computer examples and it finds patterns on its own."),
    ("What is Python?", "Python is a popular high-level programming language known for its readability and simplicity. It's widely used in web development, data science, AI, and automation."),
    ("What is the internet?", "The internet is a global network of interconnected computers that communicate using standardized protocols. It enables services like the web, email, video streaming, and social media."),
    ("What is cloud computing?", "Cloud computing means storing and accessing data and programs over the internet instead of your computer's hard drive. Services like AWS, Google Cloud, and Azure let you rent computing resources on demand."),

    # ── Health ──
    ("How much water should I drink daily?", "Most health authorities recommend drinking about 8 glasses (roughly 2 liters) of water per day, though individual needs vary based on activity level, climate, and health."),
    ("How many hours of sleep do I need?", "Adults generally need 7 to 9 hours of sleep per night. Getting enough quality sleep is essential for memory, mood, immune function, and overall health."),
    ("What is a balanced diet?", "A balanced diet includes a variety of fruits, vegetables, whole grains, lean proteins, and healthy fats. It provides all the nutrients your body needs to function properly."),

    # ── Daily Life ──
    ("What time is it?", "I'm sorry, I don't have access to real-time information like the current time. You might want to check your device's clock!"),
    ("What's the weather like?", "I can't check the current weather, but you can look it up on a weather website or app for your area."),
    ("Can you tell me a joke?", "Sure! Why don't scientists trust atoms? Because they make up everything!"),
    ("Tell me another joke.", "Why did the computer go to the doctor? It had a virus!"),
    ("Give me a fun fact.", "Did you know that honey never spoils? Archaeologists have found pots of honey in ancient Egyptian tombs that are over 3,000 years old and still perfectly edible!"),
    ("What should I eat for dinner?", "I don't know your preferences, but some popular options are pasta, stir-fry, grilled chicken with vegetables, or a hearty soup. What kind of food do you like?"),
    ("I'm bored.", "That happens! Maybe try reading a book, learning something new, going for a walk, calling a friend, or starting a creative project. What sounds interesting?"),
    ("I'm feeling sad.", "I'm sorry you're feeling that way. It's okay to feel sad sometimes. Talking to someone you trust, doing something you enjoy, or simply taking deep breaths can help. Would you like to talk about it?"),

    # ── Writing Help ──
    ("Can you write a short poem?", "Sure! Here's a short poem:\n\nThe sun sets low, the day is done,\nThe stars come out one by one.\nThe world grows quiet, calm, and still,\nAs night arrives with gentle will."),
    ("Write a haiku about nature.", "Here's a haiku:\n\nGentle mountain stream\nFlowing over ancient stones\nPeace in every drop."),
    ("Can you summarize a long text?", "Yes! Just give me the text and I can summarize it for you. I'll identify the main points and present them concisely."),
    ("Help me write an email.", "Of course! Tell me the purpose — who is it for, what's the subject, and what tone would you like (formal, casual, etc.)?"),

    # ── Advice ──
    ("How can I learn a new language?", "Learning a new language takes time and practice. I recommend: 1) Use apps like Duolingo, 2) Practice speaking with native speakers, 3) Watch shows in that language, 4) Learn a few words every day. Consistency is key!"),
    ("How do I stay motivated?", "Great question! Try these: set small achievable goals, track your progress, reward yourself for milestones, find an accountability partner, and remember why you started. What are you working on?"),
    ("Any tips for studying?", "Effective study tips: 1) Use active recall (test yourself), 2) Space out your study sessions, 3) Teach what you learn to someone else, 4) Remove distractions, 5) Take regular breaks. Good luck!"),
    ("How do I get better at programming?", "Practice is the most important thing! Build projects, read other people's code, contribute to open source, and don't be afraid to make mistakes. Start small and gradually take on bigger challenges."),

    # ── Multi-turn Conversations ──
    # These teach the model turn-taking
    ("Hello!", "Hi there! How can I help you today?", "I have a question about science.", "Sure! I love science questions. What would you like to know?"),
    ("What is the Earth made of?", "The Earth has several layers: a solid inner core of iron, a liquid outer core, a thick mantle of hot rock, and a thin crust on the surface where we live. It's like a giant layered onion!"),
    ("That's fascinating! Tell me more about the core.", "The Earth's core is incredibly hot — about 5,400°C (9,800°F), which is as hot as the surface of the Sun! The inner core is solid iron, while the outer core is liquid metal that creates Earth's magnetic field."),
    ("How do they know what's inside the Earth?", "Great question! Scientists use seismic waves from earthquakes. These waves travel differently through solid, liquid, and hot materials, so by measuring them at different points on the surface, scientists can map the Earth's interior."),
]

# ═════════════════════════════════════════════════════════════
# Extended Q&A pairs (single-turn, bulk-generated patterns)
# ═════════════════════════════════════════════════════════════

CATEGORIES = {
    "animals": [
        ("What is the largest animal on Earth?", "The blue whale is the largest animal on Earth. It can grow up to 100 feet long and weigh over 200 tons!"),
        ("How many legs does a spider have?", "Spiders have eight legs. They belong to the arachnid family, which also includes scorpions and ticks."),
        ("What do pandas eat?", "Pandas mainly eat bamboo. In fact, 99% of their diet is bamboo, and they can eat 26 to 84 pounds of it per day!"),
        ("How long do elephants live?", "Elephants can live 60 to 70 years in the wild. They are one of the longest-living land mammals."),
        ("Can birds see color?", "Yes! Many birds can see colors even better than humans. Some birds can see ultraviolet light, which is invisible to us."),
    ],
    "space": [
        ("What is the closest planet to the Sun?", "Mercury is the closest planet to the Sun. It has extreme temperatures — very hot during the day and freezing at night."),
        ("How many planets are in our solar system?", "There are 8 planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune."),
        ("What is a galaxy?", "A galaxy is a huge collection of stars, gas, dust, and dark matter held together by gravity. Our galaxy is called the Milky Way."),
        ("What is the Sun made of?", "The Sun is mostly made of hydrogen and helium. Nuclear fusion in its core converts hydrogen to helium, releasing enormous energy."),
    ],
    "history": [
        ("Who was the first president of the United States?", "George Washington was the first president of the United States, serving from 1789 to 1797."),
        ("When did the Renaissance begin?", "The Renaissance began in Italy in the 14th century (around 1300s) and spread across Europe over the next few centuries."),
        ("What was the Industrial Revolution?", "The Industrial Revolution was a period from about 1760 to 1840 when manufacturing shifted from hand production to machines, powered by steam and later electricity."),
    ],
    "geography": [
        ("What is the longest river in the world?", "The Nile River is generally considered the longest river in the world, flowing about 6,650 kilometers through northeastern Africa."),
        ("What is the tallest mountain?", "Mount Everest is the tallest mountain on Earth at 8,848 meters (29,029 feet) above sea level."),
        ("What is the smallest country?", "Vatican City is the smallest country in the world, at only about 0.44 square kilometers — smaller than many city parks!"),
    ],
    "food": [
        ("What is sushi?", "Sushi is a Japanese dish made with vinegared rice combined with various ingredients like raw fish, vegetables, and seaweed."),
        ("What is the most popular fruit in the world?", "Tomatoes are the most popular fruit globally by production volume, followed by bananas and watermelons."),
        ("Is chocolate good for you?", "Dark chocolate in moderation has health benefits — it contains antioxidants and may improve heart health. But it's also high in calories, so enjoy it in moderation!"),
    ],
}

# ═════════════════════════════════════════════════════════════
# Multi-turn conversations (builds turn-taking ability)
# ═════════════════════════════════════════════════════════════

MULTI_TURN = [
    [
        ("Hello!", "Hi! How can I help you today?"),
        ("Can you tell me about computers?", "Of course! A computer is an electronic device that processes data according to instructions. It has hardware (physical parts like CPU, memory, storage) and software (programs that run on it). What specifically would you like to know?"),
        ("What is a CPU?", "CPU stands for Central Processing Unit. It's the brain of the computer that performs calculations and executes instructions. Modern CPUs can do billions of operations per second!"),
        ("Thanks, that's helpful!", "You're welcome! Feel free to ask if you have more questions."),
    ],
    [
        ("Good morning!", "Good morning! Hope you're having a great start to your day."),
        ("I need help with math homework.", "I'd be happy to help! What math problem are you working on?"),
        ("What is the area of a circle with radius 5?", "The area of a circle is π × radius². With radius 5, that's π × 25 ≈ 78.54. The formula is A = πr²."),
        ("Can you explain why?", "Sure! Imagine slicing the circle into many thin wedges and rearranging them into a rough rectangle. The width is πr (half circumference) and the height is r, giving area = πr × r = πr²."),
        ("That makes sense now!", "Glad it clicked! Math becomes much easier when you understand the why behind the formulas."),
    ],
    [
        ("Hi!", "Hello there! What can I help you with?"),
        ("I want to learn about the solar system.", "Great topic! Our solar system consists of the Sun and everything that orbits it — 8 planets, dwarf planets, moons, asteroids, and comets. Where would you like to start?"),
        ("Tell me about Mars.", "Mars is the fourth planet from the Sun, often called the Red Planet because of its reddish appearance from iron oxide. It has the largest volcano in the solar system (Olympus Mons) and a canyon system (Valles Marineris) that makes the Grand Canyon look tiny!"),
        ("Is there water on Mars?", "Yes, but not liquid water on the surface. There's water ice at the poles and evidence that liquid water once flowed on Mars billions of years ago. Scientists are still searching for signs of ancient life!"),
        ("Could humans live there?", "It's challenging! Mars has a very thin atmosphere (mostly CO₂), extreme cold, and no breathable oxygen. But scientists and engineers are working on solutions. Perhaps one day!"),
    ],
    [
        ("Hey, can you help me write something?", "Absolutely! What kind of writing do you need help with?"),
        ("A short story about a robot.", "Here's a little story:\n\nIn a small workshop, Robot R-7 woke up for the first time. Its lights flickered on, and it looked around at the tools and parts scattered everywhere. R-7 was built to help, but it didn't know what helping meant yet.\n\nThe next day, a child came into the workshop. She was looking for her lost toy. R-7 scanned the room with its sensors and found the toy under a shelf. The child smiled — the biggest smile R-7 had ever seen. And in that moment, R-7 understood what helping meant.\n\nWhat do you think?"),
        ("That's really good!", "Thank you! I'm glad you liked it. Would you like to write another story, or would you like tips on how to write your own?"),
    ],
]

# ═════════════════════════════════════════════════════════════
# Generate Training Data
# ═════════════════════════════════════════════════════════════

def generate():
    lines = []

    # ── Single-turn conversations ──
    for sys_prompt in SYSTEM_PROMPTS:
        for item in CONVERSATIONS:
            if len(item) == 2:
                user_msg, asst_msg = item
                lines.append(f"System: {sys_prompt}")
                lines.append(f"User: {user_msg}")
                lines.append(f"Assistant: {asst_msg}")
                lines.append("")
            elif len(item) == 4:
                # Multi-turn within CONVERSATIONS
                u1, a1, u2, a2 = item
                lines.append(f"System: {sys_prompt}")
                lines.append(f"User: {u1}")
                lines.append(f"Assistant: {a1}")
                lines.append(f"User: {u2}")
                lines.append(f"Assistant: {a2}")
                lines.append("")

    # ── Category Q&A ──
    for category, qa_pairs in CATEGORIES.items():
        for user_msg, asst_msg in qa_pairs:
            sys_prompt = random.choice(SYSTEM_PROMPTS)
            lines.append(f"System: {sys_prompt}")
            lines.append(f"User: {user_msg}")
            lines.append(f"Assistant: {asst_msg}")
            lines.append("")

    # ── Multi-turn conversations ──
    for conversation in MULTI_TURN:
        sys_prompt = random.choice(SYSTEM_PROMPTS)
        lines.append(f"System: {sys_prompt}")
        for user_msg, asst_msg in conversation:
            lines.append(f"User: {user_msg}")
            lines.append(f"Assistant: {asst_msg}")
        lines.append("")

    # ── Variations: repeat with slightly different system prompts ──
    extra = []
    for line in lines:
        if line.startswith("System: ") and random.random() < 0.3:
            extra.append(f"System: {random.choice(SYSTEM_PROMPTS)}")
        else:
            extra.append(line)
    lines = extra

    text = "\n".join(lines)

    # Write
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(OUTPUT, 'w', encoding='utf-8') as f:
        f.write(text)

    # Stats
    chars = len(text)
    words = len(text.split())
    conv_count = text.count("Assistant: ")

    print("=" * 60)
    print("  对话训练数据生成完毕")
    print("=" * 60)
    print(f"  文件: {OUTPUT}")
    print(f"  大小: {chars:,} 字符 ({chars/1024:.0f} KB)")
    print(f"  单词: {words:,}")
    print(f"  对话轮次: ~{conv_count}")
    print(f"  系统提示词种类: {len(SYSTEM_PROMPTS)}")
    print(f"  问答类别: {len(CATEGORIES)}")
    print(f"  多轮对话: {len(MULTI_TURN)} 组")
    print()
    print(f"  下一步: python mini-gpt/train.py --tokenizer bpe --arch modern \\")
    print(f"           --data chat_data.txt --max-iters 5000 --block-size 256")
    print("=" * 60)


if __name__ == "__main__":
    generate()
