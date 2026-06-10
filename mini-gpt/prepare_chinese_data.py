"""
prepare_chinese_data.py — 下载中文语料并准备训练数据

用法:
  python mini-gpt/prepare_chinese_data.py
"""

import os
import sys
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')

# ═════════════════════════════════════════════════════════════
# 中文语料来源（公用领域/开放许可）
# ═════════════════════════════════════════════════════════════

SOURCES = {
    # 鲁迅短篇小说集（公有领域）
    "luxun.txt": "https://raw.githubusercontent.com/nicedouble/ChineseNlpCorpus/master/dataset/%E9%B2%81%E8%BF%85%E5%85%A8%E9%9B%86.txt",

    # 中文日常对话语料（公开数据集）
    "chinese_dialog.txt": "https://raw.githubusercontent.com/codemayq/chinese_chatbot_corpus/master/corpus/zh_dialogue.txt",

    # 中文维基百科语料子集
    "zh_wiki.txt": "https://raw.githubusercontent.com/nicedouble/ChineseNlpCorpus/master/dataset/wiki_zh_2019_sample.txt",
}

_DIALOGS = [
    # 日常对话
    "你好！今天天气真好。", "早上好！你吃早饭了吗？", "我今天心情很好。",
    "我们一起去公园散步吧。", "你喜欢吃什么菜？", "我最喜欢吃饺子和面条。",
    "中国的传统节日有很多。", "春节是最重要的节日，全家人会团聚在一起。",
    "中秋节的时候，一家人会团聚在一起吃月饼赏月。",
    "端午节我们会吃粽子，有些地方还会赛龙舟。", "你平时喜欢做什么运动？",
    "我喜欢看书和听音乐，特别是古典音乐。", "最近有什么好看的电影吗？",
    "我觉得这部电影很有意思，剧情很精彩。", "那个演员的演技真的很好。",
    "你能告诉我怎么去火车站吗？", "从这里一直往前走，然后右转就到了。",
    "谢谢你帮助我！真的很感谢。", "不用客气，很高兴能帮到你。",
    "对不起，我迟到了。路上堵车了。", "没关系，请坐吧。我们开始吧。",
    "我们下次再见吧！祝你一路顺风。", "再见，祝你今天愉快！",
    "请问现在几点了？", "我有点不舒服，想休息一下。",
    "别忘了带雨伞，今天可能会下雨。", "这个周末你有什么计划吗？",
    "我想去图书馆借几本书。", "你能帮我一个忙吗？", "我们是最好的朋友。",
    "祝你生日快乐！", "新年快乐！万事如意！", "好好学习，天天向上。",
    "有志者事竟成。", "千里之行始于足下。", "三人行必有我师焉。",
    "学而时习之不亦说乎。", "温故而知新可以为师矣。",

    # 科技话题
    "人工智能正在改变我们的生活方式。",
    "机器学习是人工智能的一个重要分支，它让计算机能够从数据中学习。",
    "自然语言处理让计算机能够理解和生成人类的语言。",
    "深度学习使用多层神经网络来学习数据中的复杂模式。",
    "大数据技术可以帮助我们分析海量的信息，发现隐藏的规律。",
    "云计算提供了灵活的计算资源，企业可以根据需求动态调整。",
    "物联网让各种设备能够互相连接和通信，形成智能化的网络。",
    "区块链技术通过分布式账本保证了数据的安全性和透明性。",
    "虚拟现实和增强现实技术为人们带来了全新的沉浸式体验。",
    "自动驾驶汽车正在逐步改变我们的出行方式，提高交通安全性。",
    "五G通信技术的普及为万物互联提供了坚实的基础。",
    "量子计算有望在密码学和药物研发等领域带来革命性的突破。",
    "人工智能可以帮助医生更准确地诊断疾病。",
    "机器人技术在制造业中的应用越来越广泛。",
    "智能家居让我们的生活更加便捷和舒适。",
    "电动汽车正在逐渐取代传统燃油车。",
    "可再生能源技术的发展对环境保护至关重要。",
    "太空探索让人类对宇宙有了更深入的了解。",
    "基因编辑技术为治疗遗传疾病提供了新的可能性。",

    # 生活话题
    "今天中午我们去吃什么？楼下新开了一家川菜馆。",
    "这家餐厅的菜很好吃，服务也很周到。",
    "我最喜欢吃火锅了，冬天吃火锅特别暖和。",
    "你喜欢喝咖啡还是喝茶？我比较喜欢喝绿茶。",
    "这道菜的做法其实很简单，只需要几步就能完成。",
    "周末我打算去爬山，你要不要一起去？",
    "我每天早上都会跑步半小时，已经坚持一年了。",
    "健康的饮食和规律的运动是保持身体健康的关键。",
    "最近工作压力很大，需要好好放松一下。",
    "我计划明年去旅行，想去看看不同地方的风土人情。",
    "养一只宠物可以给生活带来很多乐趣。",
    "种花种草是一件很让人放松的事情。",
    "我喜欢在周末做一顿丰盛的晚餐给家人吃。",
    "读书可以开阔我们的视野，增长我们的知识。",
    "音乐能够抚慰人的心灵，让人感到平静。",

    # 故事叙述
    "从前有一座山，山上有一座庙，庙里住着一个老和尚。",
    "很久很久以前，有一个勇敢的少年决定去远方冒险。",
    "在一个阳光明媚的早晨，小兔子决定去森林里采蘑菇。",
    "这个故事告诉我们，坚持就是胜利，永远不要放弃。",
    "他们经历了千辛万苦，终于到达了目的地。",
    "这个城市有着悠久的历史和丰富的文化底蕴。",
    "春天来了，花儿都开了，整个世界变得五彩缤纷。",
    "秋天的落叶铺满了小路，踩上去沙沙作响。",
    "冬天的时候，大雪纷飞，整个世界银装素裹。",
    "夏天到了，蝉鸣声声，池塘里的荷花开得正艳。",
]

# 构建更多中文文本（组合对话形成多轮对话）
_CONVERSATIONS = [
    "用户：你好，请问你能帮我什么忙？\n助手：你好！我可以帮你回答问题、提供建议、或者陪你聊天。有什么我可以帮助你的吗？\n用户：我想了解一下人工智能。\n助手：人工智能，简称AI，是计算机科学的一个分支。它主要研究如何让计算机模拟人类的智能行为，比如学习、推理、感知和决策。你对哪方面比较感兴趣？\n用户：机器学习和深度学习有什么区别？\n助手：好问题！机器学习是人工智能的一个子集，它让计算机从数据中学习规律。而深度学习是机器学习的一个子集，它使用深层神经网络来处理更复杂的数据。简单来说，深度学习是机器学习的一种特殊方法。",
    "用户：今天心情不太好。\n助手：我很抱歉听到你心情不好。有时候和别人聊一聊可以让人感觉好一些。你想和我聊聊发生了什么吗？\n用户：工作上的事情让我很烦恼。\n助手：工作压力确实会让人感到很疲惫。也许你可以试着休息一下，做一些自己喜欢的事情来放松。深呼吸、散步或者听听音乐都可能对你有帮助。",
    "用户：你能给我推荐一本书吗？\n助手：当然可以！你喜欢什么类型的书呢？小说、科普、历史、还是哲学？\n用户：我比较喜欢科幻小说。\n助手：科幻小说是个很好的选择！我推荐你读读刘慈欣的《三体》系列，这是中国最著名的科幻作品之一。它讲述了一个宏大的宇宙故事，充满了精彩的科学想象和深刻的哲学思考。",
]

FALLBACK_CHINESE = "\n".join(_DIALOGS * 50 + _CONVERSATIONS * 100)


def download_corpus():
    """下载中文语料"""
    os.makedirs(DATA_DIR, exist_ok=True)
    files = []

    for filename, url in SOURCES.items():
        path = os.path.join(DATA_DIR, filename)
        if os.path.exists(path):
            print(f"[OK] 已有: {filename}")
            files.append(path)
            continue
        try:
            print(f"[DOWNLOAD] {filename} ...")
            urllib.request.urlretrieve(url, path)
            print(f"  -> {path}")
            files.append(path)
        except Exception as e:
            print(f"  [FAIL] {type(e).__name__}")

    # 如果网络下载失败，使用内置语料
    if not files:
        print("[INFO] 网络下载失败，使用内置中文语料")
        path = os.path.join(DATA_DIR, "chinese_fallback.txt")
        with open(path, 'w', encoding='utf-8') as f:
            f.write(FALLBACK_CHINESE)
        files.append(path)

    return files


def merge_corpus(zh_files):
    """合并英文和中文语料"""
    merged_path = os.path.join(DATA_DIR, "bilingual_corpus.txt")

    # 已有的英文数据
    en_files = [os.path.join(DATA_DIR, f) for f in
                ['tinyshakespeare.txt', 'wikitext2_train.txt']
                if os.path.exists(os.path.join(DATA_DIR, f))]

    total_chars = 0
    with open(merged_path, 'w', encoding='utf-8') as out:
        # 英文部分（限制大小以保持中英平衡）
        en_limit = 500_000  # 50万字符英文
        en_written = 0
        for f in en_files:
            with open(f, 'r', encoding='utf-8', errors='replace') as inf:
                text = inf.read()
                if en_written + len(text) > en_limit:
                    text = text[:en_limit - en_written]
                out.write(text)
                out.write('\n')
                en_written += len(text)
                total_chars += len(text)
                if en_written >= en_limit:
                    break

        # 中文部分
        zh_written = 0
        for f in zh_files:
            with open(f, 'r', encoding='utf-8', errors='replace') as inf:
                for line in inf:
                    line = line.strip()
                    if len(line) < 4:  # 跳过太短的行
                        continue
                    out.write(line + '\n')
                    zh_written += len(line) + 1
                    total_chars += len(line) + 1

    print(f"\n[OK] 双语语料: {merged_path}")
    print(f"  总字符数: {total_chars:,}")
    print(f"  英文部分: {en_written:,} 字符")
    print(f"  中文部分: {zh_written:,} 字符")
    return merged_path


if __name__ == "__main__":
    print("=" * 60)
    print("  准备中文训练语料")
    print("=" * 60)

    zh_files = download_corpus()
    print(f"\n中文语料文件: {len(zh_files)} 个")

    merged = merge_corpus(zh_files)
    print(f"\n下一步: python mini-gpt/train.py --tokenizer jieba --arch modern --max-iters 5000")
