# The tipp control UI (public/), served by nginx; /api/ is proxied to tipp at tipp:8080.
#   docker build -t tipp-web web
FROM nginx:alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY public /usr/share/nginx/html
