# ⚠️ IMPORTANT WARNINGS & CAUTIONS

**Generated with Claude Sonnet 4.5 | Last Updated: March 2026**

This tool is designed **exclusively for synthetic dataset generation** using the MiniMax API. Before using this codebase, please read and understand the following warnings:

---

## 🚨 Security & API Key Management

### **NEVER COMMIT YOUR API KEYS**
- **CRITICAL**: Your `.env` file contains sensitive API credentials that can result in unauthorized usage and financial charges
- Always add `.env` to `.gitignore` before committing to version control
- Use `.env.example` as a template and keep your actual `.env` file local only
- If you accidentally commit credentials:
  1. **IMMEDIATELY** revoke the exposed API key at https://platform.minimaxi.com
  2. Generate a new API key
  3. Use `git filter-branch` or BFG Repo-Cleaner to remove credentials from git history
  4. Force-push the cleaned history (⚠️ breaks existing clones)

### **API Key Best Practices**
- Treat API keys like passwords - never share them
- Regularly rotate your API keys (monthly recommended)
- Monitor your MiniMax dashboard for unexpected usage
- Set up billing alerts to catch unauthorized usage early
- Use separate API keys for development and production

---

## 💰 Cost Management

### **This Tool Costs Real Money**
- Every API call to MiniMax charges your account based on token usage
- Default configuration (`--batches 375 --examples-per-batch 12`) generates ~4,500 examples
- **Estimated cost**: $10-30 USD depending on model and configuration
- The tool will NOT warn you before spending - YOU must manage your budget

### **Cost Protection Measures**
1. **Start small**: Always test with `--batches 10` first (~$0.30-0.50)
2. **Use --dry-run**: Verify prompts and cost estimates before running
3. **Set billing limits**: Configure spending caps in your MiniMax account dashboard
4. **Monitor the progress bar**: The tool shows estimated costs during generation
5. **Check state files**: `<output>.state.json` tracks cumulative spending

### **If Credits Run Out**
- Generation stops immediately with a clear error message
- All data written so far is safely saved to disk
- Top up your account and re-run the same command to resume
- State is preserved automatically - no data loss

---

## 📊 Dataset Quality & Validation

### **AI-Generated Content Limitations**
- This tool generates **synthetic training data** - content may contain:
  - Technical inaccuracies or outdated information
  - Hallucinated package names, APIs, or code patterns
  - Biases present in the underlying LLM training data
  - Edge cases that don't reflect real-world distributions

### **Always Validate Generated Data**
- **Manual review**: Spot-check 5-10% of generated examples for quality
- **Technical accuracy**: Verify code snippets, error messages, and solutions
- **Diversity check**: Ensure categories and difficulties are well-distributed
- **Deduplication**: The tool auto-deduplicates, but similar scenarios may still appear
- **Domain expertise**: Have subject matter experts review before using for training

### **Not a Replacement for Real Data**
- Synthetic data should augment, not replace, human-curated datasets
- Real production error logs, user queries, and edge cases are irreplaceable
- Use this for data augmentation, exploration, or bootstrapping only

---

## ⚖️ Legal & Ethical Considerations

### **Terms of Service Compliance**
- **Review MiniMax ToS**: Ensure your use case complies with their Acceptable Use Policy
- **Commercial usage**: Verify your MiniMax plan allows commercial dataset generation
- **Resale restrictions**: Check if generated data can be resold or redistributed
- **Attribution**: Some API providers require attribution for AI-generated content

### **Intellectual Property**
- Generated datasets may be subject to copyright or licensing restrictions
- Models trained on synthetic data inherit any legal constraints
- Consult a legal professional if using for commercial products

### **Ethical Use**
- Do NOT generate datasets for:
  - Harmful, illegal, or unethical applications
  - Misinformation or disinformation campaigns
  - Privacy-violating surveillance systems
  - Deepfakes or impersonation tools
  - Discriminatory or biased AI systems
- Ensure your use case aligns with responsible AI principles

---

## 🔧 Technical Limitations & Gotchas

### **API Rate Limits**
- MiniMax enforces rate limits (exact values vary by plan)
- Built-in exponential backoff handles transient 429 errors
- Persistent rate limiting may require reducing `--batches` or adding delays
- Contact MiniMax support for enterprise rate limit increases

### **Output Token Limits**
- MiniMax models have maximum output token limits (typically 4096-16384 tokens)
- `--examples-per-batch 15` is the recommended maximum for `abab6.5s-chat`
- Higher values may result in truncated JSON and parsing failures
- Monitor parse failure rates - if >10%, reduce batch size

### **Resume Behavior**
- State tracking assumes batch indices are deterministic
- Changing `--batches`, `--examples-per-batch`, or `--categories-per-batch` mid-run may cause issues
- If you modify parameters, delete `<output>.state.json` to start fresh
- Manual edits to output files will corrupt deduplication - avoid editing `.jsonl` directly

### **File System Requirements**
- Output directory must be writable with sufficient disk space
- Large runs (10K+ examples) generate 5-50 MB files
- State files use atomic writes (`rename()`) - some network filesystems may not support this
- Ensure output path is on a local or fully POSIX-compliant filesystem

---

## 🐛 Error Handling & Recovery

### **Common Failure Modes**
1. **JSON Parse Failures** (~2-5% of batches)
   - Model occasionally generates malformed JSON
   - Parser attempts multiple recovery strategies
   - Failed batches are skipped and logged - re-run if needed

2. **Network Timeouts** (rare)
   - Exponential backoff retries 6 times automatically
   - Persistent failures marked as failed batches
   - Check your internet connection and MiniMax status page

3. **Credit Exhaustion** (stops immediately)
   - Clear error message with instructions
   - All data safe on disk - resume after topping up

4. **Keyboard Interrupt** (Ctrl+C)
   - Graceful shutdown - current batch may be lost
   - State saved - re-run to resume

### **Data Safety**
- Each batch is flushed to disk immediately after writing
- `os.fsync()` ensures OS-level durability
- A crash loses at most the current in-flight batch
- State files use atomic rename to prevent corruption

---

## 📈 Performance & Resource Usage

### **System Requirements**
- **RAM**: 500 MB - 2 GB (mostly for JSON parsing large batches)
- **CPU**: Minimal (I/O bound, not compute-intensive)
- **Network**: Stable internet connection required
- **Disk**: 1-50 MB per 1,000 examples (varies by content length)

### **Runtime Estimates**
- Default configuration: ~5-6 hours for 4,500 examples
- Network latency dominates (each API call takes 3-15 seconds)
- Progress bar shows real-time throughput and cost tracking
- Run in `tmux` or `screen` for long-running jobs

---

## 🛡️ Safety Checklist Before Running

- [ ] `.env` file is in `.gitignore`
- [ ] API key is valid and has sufficient credits
- [ ] Billing alerts configured in MiniMax dashboard
- [ ] Started with `--dry-run` to verify prompt and cost
- [ ] Tested with `--batches 10` before full run
- [ ] Output directory has sufficient disk space
- [ ] Running in `tmux`/`screen` for long jobs
- [ ] Reviewed MiniMax ToS and Acceptable Use Policy
- [ ] Planned manual validation process for generated data

---

## 📞 Support & Resources

- **MiniMax API Docs**: https://www.minimaxi.com/document/guides
- **MiniMax Dashboard**: https://platform.minimaxi.com
- **Rate Limits & Pricing**: Check your account plan details
- **Issues with this tool**: Open a GitHub issue (if open-sourced)

---

## 🔄 Updates & Maintenance

This tool was generated using Claude Sonnet 4.5 in **March 2026**. Be aware:
- MiniMax API endpoints, pricing, or behavior may change over time
- Update `DEFAULT_BASE_URL` in `minimax_client.py` if endpoints change
- Adjust cost estimation in `CompletionResult.estimated_cost_usd` if pricing changes
- Monitor MiniMax changelogs for breaking changes

---

**By using this tool, you acknowledge that you have read and understood these warnings and accept full responsibility for API costs, data quality, legal compliance, and ethical usage.**

**When in doubt, start small, validate often, and consult experts.**
