# Web Providers

Web providers connect directly to LLM vendors' web interfaces using browser sessions,
giving you access to free tiers without API keys.

**Note:** Automated web access may conflict with vendors' Terms of Service.
Personal use at low request rates is generally tolerated, but proceed at your own discretion.

## Supported Providers

| Model prefix | Provider | Auth method |
|---|---|---|
| `deepseek-web/deepseek-chat` | DeepSeek (Web) | Cookie paste |
| `claude-web/claude-sonnet-4-5` | Claude.ai (Web) | Cookie paste |
| `gemini-web/gemini-2.0-flash` | Gemini (Web) | Google OAuth |
| `kimi-web/kimi-latest` | Kimi (Web) | Cookie paste |
| `doubao-web/doubao-pro-32k` | Doubao (Web) | Cookie paste |
| `qwen-web/qwen-max` | Qwen (Web) | Cookie paste |

## Login

```bash
# Cookie-based providers
nanobot provider login deepseek-web
nanobot provider login claude-web
nanobot provider login kimi-web
nanobot provider login doubao-web
nanobot provider login qwen-web

# OAuth-based
nanobot provider login gemini-web
```

Follow the on-screen instructions. Sessions are stored in
`~/.config/nanobot/web_sessions/<provider>.json` (permissions 600).

## Using a web provider

In your nanobot config (`~/.nanobot/config.yaml`):

```yaml
agents:
  defaults:
    model: deepseek-web/deepseek-chat
```

## Session expiry

Cookie sessions expire in 7–30 days. When your session expires, nanobot will
print a message with the exact login command to re-authenticate.

**Gemini:** OAuth access tokens expire in 1 hour. Re-run `nanobot provider login gemini-web` to refresh.

## Logout

```bash
nanobot provider logout deepseek-web
```
