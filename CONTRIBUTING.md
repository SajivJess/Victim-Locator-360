# Contributing to Victim Locator 360 (VL360)

Thank you for your interest in improving **Victim Locator 360**! Contributions that improve reliability, hardware compatibility, safety, documentation, or test coverage are very welcome.

## How to Contribute

1. **Fork the repository** and create a feature or fix branch from `main`:
   ```bash
   git checkout -b fix/short-description
   ```
2. **Keep secrets and hardware defaults local:**
   - Never commit `.env`, `.db` files, model binaries (`*.pt`), or private LAN IP addresses.
   - Configure credentials and hardware endpoints via `.env` (see `.env.example`).
3. **Test your changes locally:**
   - Verify Python syntax and imports (`python -m compileall .`).
   - Run the Flask app locally and verify routes (`/`, `/login`, `/esp32`, `/data`, `/check`, `/mapping`, `/visualize`).
   - Run a secret/hardcoded-IP scan before opening a pull request.
4. **Open a Pull Request** against `main` with a clear description of what changed and how you verified it.

## Code of Conduct

Be respectful, collaborative, and constructive in issues and pull requests.
