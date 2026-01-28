from bidi.algorithm import get_display
import arabic_reshaper
import pickle

class CharTokenizer:
    def __init__(self, text):
        self.text = text
        
    def getStats(self, tkns):
        hashmap = {}
        for pair in zip(tkns, tkns[1:]):
            if pair in hashmap:
                hashmap[pair] += 1
            else:
                hashmap[pair] = 1
        return hashmap

    def merge(self, tokens, pair, index):
        new = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                new.append(index)
                i += 2
            else:
                new.append(tokens[i])
                i += 1
        return new

    def train(self, num_merges):
        tokens = list(self.text.encode('utf-8'))
        
        print(f"Initial tokens: {len(tokens)}")
        print(f"Initial vocab: {len(set(tokens))} unique bytes")
        
        merges = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}
        
        for i in range(num_merges):
            stats = self.getStats(tokens)
            top_pair = max(stats, key=stats.get)
            idx = 256 + i
                        
            try:
                part1 = vocab[top_pair[0]].decode('utf-8')
                part2 = vocab[top_pair[1]].decode('utf-8')
                print(f"  Part 1 (token {top_pair[0]}): '{get_display(arabic_reshaper.reshape(part1))}'")
                print(f"  Part 2 (token {top_pair[1]}): '{get_display(arabic_reshaper.reshape(part2))}'")
            except:
                print(f"  Part 1 (token {top_pair[0]}): bytes {list(vocab[top_pair[0]])}")
                print(f"  Part 2 (token {top_pair[1]}): bytes {list(vocab[top_pair[1]])}")
            
            tokens = self.merge(tokens, top_pair, idx)
            merges[top_pair] = idx
            vocab[idx] = vocab[top_pair[0]] + vocab[top_pair[1]]
            
            if (i + 1) % 100 == 0 or i < 10:
                print(f"Merge {i+1}: {top_pair} -> {idx} (count: {stats[top_pair]})")
                try:
                    result = vocab[idx].decode('utf-8')
                    print(f"  '{get_display(arabic_reshaper.reshape(result))}'")
                except:
                    pass
        
        original_size = len(list(self.text.encode('utf-8')))
        print(f"\nCompression: {len(tokens)}/{original_size} = {len(tokens)/original_size*100:.1f}%")
        
        return tokens, merges, vocab

    def encode(self, text, merges):
        tokens = list(text.encode('utf-8'))
        for (p0, p1), idx in merges.items():
            tokens = self.merge(tokens, (p0, p1), idx)
        return tokens

    def decode(self, tokens, vocab):
        byte_sequence = b"".join(vocab[idx] for idx in tokens)
        return byte_sequence.decode('utf-8')

    def char_pair_stats(self):
        tokens = list(self.text)
        print(f"Current token count (character-level): {len(tokens)}")
        print(f"Unique tokens (vocab size): {len(set(tokens))}")
        
        stats = self.getStats(tokens)
        print("Character Pair stats (top 10):", stats[:10])
        print("Most Common pair:", stats[0][0], "with count:", stats[0][1])
        print("The characters are:",
              get_display(arabic_reshaper.reshape(stats[0][0][0])),
              "and",
              get_display(arabic_reshaper.reshape(stats[0][0][1])))

    def byte_pair_stats(self):
        byte_tokens = list(self.text.encode('utf-8'))
        print(f"Current token count (byte-level): {len(byte_tokens)}")
        print(f"Unique tokens (vocab size): {len(set(byte_tokens))}")
        
        byte_stats = self.getStats(byte_tokens)
        print("Byte Pair stats (top 10):", byte_stats[:10])
        most_common_byte_pair = byte_stats[0][0]
        count = byte_stats[0][1]
        print("Most Common BYTE pair:", most_common_byte_pair, "with count:", count)
        print("CHARACTER PAIRS (from byte-level perspective):")
        
        char_tokens = list(self.text)  
        char_stats = self.getStats(char_tokens)
        
        print("Top 10 character pairs:", char_stats[:10])
        most_common_char_pair = char_stats[0][0]
        char_count = char_stats[0][1]
        print("Most Common CHARACTER pair:", most_common_char_pair, "with count:", char_count)
        print("The characters are:",
              get_display(arabic_reshaper.reshape(most_common_char_pair[0])),
              "and",
              get_display(arabic_reshaper.reshape(most_common_char_pair[1])))
        
        pair_as_string = most_common_char_pair[0] + most_common_char_pair[1]
        bytes_used = len(pair_as_string.encode('utf-8'))
        print(f"This character pair uses {bytes_used} bytes in UTF-8")

with open("arabic.txt", 'r', encoding='utf-8') as f:
    text = f.read()

tokenizer = CharTokenizer(text)
tokens, merges, vocab = tokenizer.train(num_merges=31744)

with open('arabic_tokenizer.pkl', 'wb') as f:
    pickle.dump({'merges': merges, 'vocab': vocab}, f)
print("\nTokenizer saved to arabic_tokenizer.pkl")


test_text = "في هذا السياق"
encoded = tokenizer.encode(test_text, merges)
decoded = tokenizer.decode(encoded, vocab)
print(f"Original: '{get_display(arabic_reshaper.reshape(test_text))}'")
print(f"Bytes: {len(test_text.encode('utf-8'))}")
print(f"Tokens: {len(encoded)}")
print(f"Compression: {len(encoded)/len(test_text.encode('utf-8'))*100:.1f}%")
print(f"Decoded: '{get_display(arabic_reshaper.reshape(decoded))}'")
print(f"Match: {'Good' if test_text == decoded else 'Bad'}")
