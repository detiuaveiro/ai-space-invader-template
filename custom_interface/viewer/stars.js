// Decorative page background only; never reads or changes the game state.
const sky = document.getElementById('shooting-stars');
const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');
let nextStar = null;

function launchStar() {
    const star = document.createElement('span');
    const angle = Math.random() * Math.PI * 2;
    const vx = Math.cos(angle);
    const vy = Math.sin(angle);
    const width = window.innerWidth;
    const height = window.innerHeight;
    // Pick a point near the middle, then extend the trajectory past both edges.
    const centerX = width * (0.25 + Math.random() * 0.5);
    const centerY = height * (0.25 + Math.random() * 0.5);
    const extent = Math.hypot(width, height) + 100;
    const bend = (Math.random() - 0.5) * 32;
    const hues = ['245, 245, 245', '100, 181, 255', '255, 209, 102'];
    star.className = 'shooting-star';
    star.style.setProperty('--x', `${centerX - vx * extent}px`);
    star.style.setProperty('--y', `${centerY - vy * extent}px`);
    star.style.setProperty('--dx', `${vx * extent * 2}px`);
    star.style.setProperty('--dy', `${vy * extent * 2}px`);
    star.style.setProperty('--bend-x', `${-vy * bend}px`);
    star.style.setProperty('--bend-y', `${vx * bend}px`);
    star.style.setProperty('--angle', `${angle}rad`);
    star.style.setProperty('--duration', `${3.5 + Math.random() * 2}s`);
    star.style.setProperty('--star-color', hues[Math.floor(Math.random() * hues.length)]);
    star.addEventListener('animationend', () => star.remove(), { once: true });
    sky.append(star);
}

function scheduleStar() {
    if (motionPreference.matches || document.hidden) return;
    nextStar = window.setTimeout(
        () => {
            nextStar = null;
            if (motionPreference.matches || document.hidden) return;
            const count = Math.random() < 0.55 ? 2 + Math.floor(Math.random() * 3) : 1;
            for (let i = 0; i < count; i++) launchStar();
            scheduleStar();
        },
        900 + Math.random() * 1500,
    );
}

function restart() {
    window.clearTimeout(nextStar);
    nextStar = null;
    scheduleStar();
}

motionPreference.addEventListener('change', restart);
document.addEventListener('visibilitychange', restart);
scheduleStar();
