# The tipp control UI (public/), served by nginx; /api/ is proxied to tipp.
#   docker build -t tipp-web web
#   docker run --rm -p 8000:80 -e TIPP_UPSTREAM=my-tipp-host:8080 tipp-web
FROM nginx:alpine
# nginx.conf is a template: the image's entrypoint fills in ${TIPP_UPSTREAM} and
# ${NGINX_LOCAL_RESOLVERS} (the container's DNS servers) when it starts
ENV TIPP_UPSTREAM=tipp:8080 NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1
COPY nginx.conf /etc/nginx/templates/default.conf.template
COPY public /usr/share/nginx/html
