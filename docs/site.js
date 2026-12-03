const toggles = [...document.querySelectorAll('[data-input]')];
for (const button of toggles) {
  button.addEventListener('click', () => {
    const present = button.getAttribute('aria-pressed') !== 'true';
    button.setAttribute('aria-pressed', String(present));
    button.textContent = present ? 'Present' : 'Missing';
    button.closest('.signal-row').classList.toggle('is-missing', !present);
    const valid = toggles.some(item => item.getAttribute('aria-pressed') === 'true');
    document.getElementById('demo-status').textContent = valid ? 'valid' : 'unavailable';
    document.getElementById('demo-valid').textContent = `valid: ${valid}`;
  });
}
const copy = document.getElementById('copy-command');
copy?.addEventListener('click', async () => {
  const status = document.getElementById('copy-status');
  try {
    await navigator.clipboard.writeText(document.getElementById('commands').textContent);
    status.textContent = 'Commands copied.';
  } catch {
    status.textContent = 'Select the commands above and copy them manually.';
  }
});
