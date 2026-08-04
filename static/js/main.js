// Navbar scroll transition style toggles
window.addEventListener('scroll', () => {
    const navbar = document.querySelector('.navbar');
    if (navbar) {
        navbar.classList.toggle('scrolled', window.scrollY > 20);
    }
});

// Flash messages automatic smooth dismissal
setTimeout(() => {
    document.querySelectorAll('.flash-card').forEach(card => {
        card.style.transition = 'opacity 0.5s, transform 0.5s';
        card.style.opacity = '0';
        card.style.transform = 'translateY(-12px)';
        setTimeout(() => card.remove(), 500);
    });
}, 4000);

// Smooth linear reveal animation observers
const scrollObserver = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            entry.target.classList.add('in-view');
            scrollObserver.unobserve(entry.target);
        }
    });
}, { threshold: 0.1 });

document.querySelectorAll('.reveal-scroll, .stat-card, .chart-card, .table-card').forEach(el => scrollObserver.observe(el));
