from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "unsloth/Llama-3.2-1B"

print("Loading model...")
print("NOTE: Using CPU + float32 for fully deterministic results")
print("(This will be slower but guarantees correct decoding)")
print()

# Set seeds for reproducibility
torch.manual_seed(42)
torch.use_deterministic_algorithms(True, warn_only=True)

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, dtype=torch.float32)
model = model.to('cpu')  # Force CPU for determinism
model.eval()


def get_token_rank(context_ids, target_id):
    """Get the rank of a specific token in the probability distribution."""
    with torch.no_grad():
        # Handle empty context
        if len(context_ids) == 0:
            context_ids = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else [128000]

        input_tensor = torch.tensor([context_ids], dtype=torch.long).to(model.device)
        outputs = model(input_tensor)
        logits = outputs.logits[0, -1]
        sorted_ids = torch.argsort(logits, descending=True)
        rank = (sorted_ids == target_id).nonzero(as_tuple=True)[0].item()
    return rank


def hide_message(secret_text, prompt, secret_context="", verbose=True):
    """Hide a secret message in stegotext."""
    if verbose:
        print("  [1/2] Encoding secret to ranks...")

    # Optional: prepend context to secret for better ranks
    if secret_context:
        full_secret = secret_context + " " + secret_text
        if verbose:
            print(f"       Using context: {repr(secret_context)}")
    else:
        full_secret = secret_text

    # Step 1: Encode secret to ranks (in its own context)
    secret_ids = tokenizer.encode(full_secret, add_special_tokens=False)
    ranks = []
    context = []

    for token_id in secret_ids:
        rank = get_token_rank(context, token_id)
        ranks.append(rank)
        context.append(token_id)

    # Calculate quality metrics
    avg_rank = sum(ranks) / len(ranks)
    max_rank = max(ranks)

    if verbose:
        print(f"       Secret: {len(secret_ids)} tokens")
        print(f"       Ranks: {ranks}")
        print(f"       Average rank: {avg_rank:.1f}, Max rank: {max_rank}")

        # Warn if ranks are very high
        if avg_rank > 500 or max_rank > 2000:
            print(f"       ⚠️  WARNING: High ranks detected! Stegotext may be low quality.")
            print(f"       TIP: Try a longer prompt or add context to your secret")

        print("  [2/2] Generating stegotext from ranks...")

    # Step 2: Generate stegotext from ranks (in prompt context)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    context_ids = prompt_ids.copy()
    stego_ids = []

    for rank in ranks:
        with torch.no_grad():
            input_tensor = torch.tensor([context_ids], dtype=torch.long).to(model.device)
            outputs = model(input_tensor)
            logits = outputs.logits[0, -1]
            sorted_ids = torch.argsort(logits, descending=True)
            token_id = sorted_ids[rank].item()
            stego_ids.append(token_id)
            context_ids.append(token_id)

    stegotext = tokenizer.decode(stego_ids)
    if verbose:
        print(f"       Stegotext: {len(stego_ids)} tokens")

    return stegotext, ranks, full_secret


def reveal_message(stegotext, prompt):
    """Reveal the secret message from stegotext."""
    print("  [1/3] Tokenizing stegotext...")
    # Step 1: Tokenize stegotext
    stego_ids = tokenizer.encode(stegotext, add_special_tokens=False)
    print(f"       Stegotext: {len(stego_ids)} tokens")

    print("  [2/3] Extracting ranks from stegotext...")
    # Step 2: Extract ranks from stegotext (in prompt context)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    context_ids = prompt_ids.copy()
    ranks = []

    for token_id in stego_ids:
        rank = get_token_rank(context_ids, token_id)
        ranks.append(rank)
        context_ids.append(token_id)

    print(f"       Extracted ranks: {ranks}")

    print("  [3/3] Recovering secret from ranks...")
    # Step 3: Recover secret from ranks (in empty context)
    context = []
    secret_ids = []

    for rank in ranks:
        with torch.no_grad():
            # Handle empty context
            if len(context) == 0:
                ctx = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else [128000]
            else:
                ctx = context

            input_tensor = torch.tensor([ctx], dtype=torch.long).to(model.device)
            outputs = model(input_tensor)
            logits = outputs.logits[0, -1]
            sorted_ids = torch.argsort(logits, descending=True)
            token_id = sorted_ids[rank].item()
            secret_ids.append(token_id)
            context.append(token_id)

    secret = tokenizer.decode(secret_ids)
    return secret


def generate_prompts(num_prompts=10, used_combinations=None):
    """Generate diverse prompts using the LLM."""
    prompt_starters = [
        "Write a detailed, flowing story about",
        "Compose an elaborate description of",
        "Create a vivid narrative about",
        "Write an extensive essay discussing",
        "Generate a comprehensive guide about",
        "Craft a detailed poem describing",
        "Write a thorough explanation of",
        "Develop a rich story involving",
        "Compose a detailed account of",
        "Write an in-depth analysis of"
    ]

    topics = [
        "ancient civilizations and their mysterious artifacts",
        "a journey through an enchanted forest at dawn",
        "the art of traditional Japanese tea ceremonies",
        "life in a futuristic underwater city",
        "the daily adventures of a curious mountain goat",
        "the secret language of migratory birds",
        "a master craftsman creating a legendary sword",
        "the discovery of a hidden library in Antarctica",
        "the lifecycle of stars in distant galaxies",
        "a cook preparing an elaborate medieval feast",
        "the relationship between light and shadow in art",
        "ancient techniques of natural medicine",
        "the construction of Gothic cathedrals",
        "life aboard a 19th century sailing ship",
        "the migration patterns of monarch butterflies"
    ]

    import random

    if used_combinations is None:
        used_combinations = set()

    prompts = []
    attempts = 0
    max_attempts = num_prompts * 10  # Avoid infinite loop

    while len(prompts) < num_prompts and attempts < max_attempts:
        starter = random.choice(prompt_starters)
        topic = random.choice(topics)
        combination = (starter, topic)

        if combination not in used_combinations:
            prompts.append(f"{starter} {topic}")
            used_combinations.add(combination)

        attempts += 1

    return prompts, used_combinations


def test_multiple_prompts(secret, secret_context, num_prompts=10, used_combinations=None):
    """Generate multiple prompts and test stegotext quality for each."""
    print(f"\nGenerating {num_prompts} different prompts...")
    prompts, used_combinations = generate_prompts(num_prompts, used_combinations)

    print(f"Testing stegotext quality for each prompt...")
    results = []

    for i, prompt in enumerate(prompts, 1):
        print(f"  Testing {i}/{num_prompts}...", end='\r')
        stegotext, ranks, full_secret = hide_message(secret, prompt, secret_context, verbose=False)
        avg_rank = sum(ranks) / len(ranks)
        max_rank = max(ranks)

        results.append({
            'prompt': prompt,
            'stegotext': stegotext,
            'ranks': ranks,
            'avg_rank': avg_rank,
            'max_rank': max_rank,
            'full_secret': full_secret
        })

    print(f"  Testing {num_prompts}/{num_prompts}... Done!")

    # Sort by avg_rank (best quality first)
    results.sort(key=lambda x: x['avg_rank'])

    return results, used_combinations


# Interactive usage
if __name__ == "__main__":
    print("=== LLM Steganography Tool ===")
    print()
    print("How it works:")
    print("• To HIDE: secret message + prompt → stegotext")
    print("• To REVEAL: stegotext + prompt → secret message")
    print()

    mode = input("Choose mode (hide/reveal): ").strip().lower()

    if mode == "hide":
        print()
        print("💡 TIP: For better quality stegotext:")
        print("   • Use LONGER, more detailed prompts")
        print("   • Add context to your secret message (optional)")
        print()

        secret = input("Enter secret message: ").strip()

        print("\nOptional: Add context to improve ranks (or press Enter to skip)")
        print("Example: 'The following is a meeting plan:'")
        secret_context = input("Context: ").strip()

        print("\nPrompt selection:")
        print("  1. Enter your own prompt")
        print("  2. Generate 10 prompts and choose the best quality")
        prompt_choice = input("\nChoose (1/2): ").strip()

        if prompt_choice == "2":
            # Generate and test multiple prompts with ability to regenerate
            used_combinations = None
            selected = None

            while selected is None:
                results, used_combinations = test_multiple_prompts(secret, secret_context, num_prompts=10, used_combinations=used_combinations)

                # All results have same quality (ranks are from the secret, not prompt)
                avg_rank = results[0]['avg_rank']
                if avg_rank < 200:
                    quality = "✓ GOOD"
                elif avg_rank < 500:
                    quality = "⚠ FAIR"
                else:
                    quality = "✗ POOR"

                print("\n" + "="*70)
                print(f"STEGOTEXT OPTIONS - {quality} quality (avg rank: {avg_rank:.1f})")
                print("="*70)
                print("\nNote: All options have the same quality (determined by your secret).")
                print("Choose based on which stegotext looks most natural/innocent.")
                print()

                for i, result in enumerate(results, 1):
                    print("="*70)
                    print(f" OPTION {i}")
                    print("="*70)
                    print("Stegotext:")
                    print(result['stegotext'])
                    print("-"*70)
                    print("Prompt:")
                    print(result['prompt'])
                    print("="*70)
                    print()

                selection = input("Select option (1-10), or 0 to generate 10 more: ").strip()

                try:
                    idx = int(selection)
                    if idx == 0:
                        print("\nGenerating 10 more options...")
                        continue
                    elif idx >= 1 and idx <= len(results):
                        selected = results[idx - 1]
                    else:
                        print("Invalid selection")
                        exit(1)
                except ValueError:
                    print("Invalid selection")
                    exit(1)

            prompt = selected['prompt']
            stegotext = selected['stegotext']
            ranks = selected['ranks']
            full_secret = selected['full_secret']

        else:
            # Manual prompt entry
            print("\nEnter a DETAILED prompt (the longer, the better!)")
            print("Bad:  'Write a poem'")
            print("Good: 'Write a detailed, flowing poem about ancient civilizations'")
            prompt = input("Prompt (key): ").strip()

            print("\nHiding message...")
            stegotext, ranks, full_secret = hide_message(secret, prompt, secret_context)

        # Check quality
        avg_rank = sum(ranks) / len(ranks)
        if avg_rank < 200:
            quality = "✓ GOOD"
        elif avg_rank < 500:
            quality = "⚠ FAIR"
        else:
            quality = "✗ POOR"

        print("\n" + "="*70)
        print("ENCODING COMPLETE")
        print("="*70)
        print(f"\n🔒 SECRET MESSAGE:")
        print(f"   {secret}")
        if secret_context:
            print(f"   (with context: {repr(secret_context)})")
        print(f"\n🔑 PROMPT (keep this secret!):")
        print(f"   {prompt}")
        print(f"\n📊 QUALITY: {quality} (avg rank: {avg_rank:.1f})")
        print(f"\n📄 STEGOTEXT (copy everything between the markers):")
        print("   " + "-"*60)
        print("   <<<START>>>")
        print(stegotext, end='')
        print("<<<END>>>")
        print("   " + "-"*60)
        print()
        print("⚠️  IMPORTANT: When copying, include everything between")
        print("   <<<START>>> and <<<END>>> (not including the markers themselves)")
        print("="*70)

        # Also save to file for convenience
        with open('stegotext.txt', 'w') as f:
            f.write(stegotext)
        print(f"\n✓ Also saved to stegotext.txt for easier copying")

        # Save metadata
        with open('stego_metadata.txt', 'w') as f:
            f.write(f"Secret: {secret}\n")
            if secret_context:
                f.write(f"Context: {secret_context}\n")
            f.write(f"Prompt: {prompt}\n")
            f.write(f"Quality: {quality} (avg rank: {avg_rank:.1f})\n")
        print(f"✓ Metadata saved to stego_metadata.txt")

    elif mode == "reveal":
        print()
        print("Options:")
        print("  1. Paste stegotext (then press Enter)")
        print("  2. Load from stegotext.txt file")
        choice = input("\nChoose (1/2): ").strip()

        if choice == "2":
            try:
                with open('stegotext.txt', 'r') as f:
                    stegotext = f.read()
                print("✓ Loaded from stegotext.txt")
            except FileNotFoundError:
                print("Error: stegotext.txt not found")
                exit(1)
        else:
            print()
            stegotext = input("Paste stegotext: ")

        prompt = input("Enter the prompt (key): ").strip()

        print("\nRevealing message...")
        secret = reveal_message(stegotext, prompt)

        print("\n" + "="*70)
        print("SECRET REVEALED")
        print("="*70)
        print(f"\n{secret}")
        print("\n" + "="*70)

    else:
        print("Invalid mode. Please choose 'hide' or 'reveal'.")
