(function () {
    var NEW_YORK = { lat: 40.7128, lon: -74.006 };
    var ORANGE = '#ff6a00';
    var SHADE_W = 360;
    var SHADE_H = 180;
    var SHADE_MS = 15000;

    var scriptEl = document.currentScript;
    var scriptBase = scriptEl && scriptEl.src ? scriptEl.src.replace(/[^/]+$/, '') : './js/';

    var width, height, dpr, largeHeader, canvas, ctx;
    var world = null;
    var countryPath = null;
    var layout = null;
    var userLocation = { lat: NEW_YORK.lat, lon: NEW_YORK.lon };
    var shadeCanvas = null;
    var shadeAt = 0;
    var staticCanvas = null;
    var staticCtx = null;
    var animateHeader = true;

    if (!document.getElementById('demo-canvas')) {
        return;
    }

    init();

    function init() {
        largeHeader = document.getElementById('large-header');
        canvas = document.getElementById('demo-canvas');
        ctx = canvas.getContext('2d');
        staticCanvas = document.createElement('canvas');
        staticCtx = staticCanvas.getContext('2d');
        shadeCanvas = document.createElement('canvas');
        shadeCanvas.width = SHADE_W;
        shadeCanvas.height = SHADE_H;

        resize();
        locateUser();
        if (window.ATLAS_WORLD) {
            world = window.ATLAS_WORLD;
            rebuildCountryPath();
            rebuildStatic();
        } else {
            loadWorld();
        }

        window.addEventListener('resize', resize);
        window.addEventListener('scroll', scrollCheck);
        requestAnimationFrame(tick);
    }

    function loadWorld() {
        fetch(scriptBase + 'world.geo.json')
            .then(function (res) {
                if (!res.ok) {
                    throw new Error('world map failed to load');
                }
                return res.json();
            })
            .then(function (data) {
                world = data;
                rebuildCountryPath();
                rebuildStatic();
            })
            .catch(function () {
                world = null;
                rebuildStatic();
            });
    }

    function locateUser() {
        if (!navigator.geolocation) {
            return;
        }

        navigator.geolocation.getCurrentPosition(
            function (pos) {
                userLocation = {
                    lat: pos.coords.latitude,
                    lon: pos.coords.longitude
                };
            },
            function () {
                userLocation = { lat: NEW_YORK.lat, lon: NEW_YORK.lon };
            },
            {
                enableHighAccuracy: false,
                timeout: 5000,
                maximumAge: 60 * 60 * 1000
            }
        );
    }

    function scrollCheck() {
        animateHeader = (document.body.scrollTop || document.documentElement.scrollTop || 0) <= height;
    }

    function resize() {
        width = window.innerWidth;
        height = window.innerHeight;
        dpr = window.devicePixelRatio || 1;

        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
        canvas.style.width = width + 'px';
        canvas.style.height = height + 'px';
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        staticCanvas.width = canvas.width;
        staticCanvas.height = canvas.height;
        staticCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

        if (largeHeader) {
            largeHeader.style.height = height + 'px';
        }

        layout = getLayout(width, height);
        rebuildCountryPath();
        shadeAt = 0;
        rebuildStatic();
    }

    function getLayout(w, h) {
        var mapAspect = 2;
        var pad = Math.min(w, h) * 0.07;
        var availW = Math.max(160, w - pad * 2);
        var availH = Math.max(80, h - pad * 2);
        var mapW;
        var mapH;

        if (availW / availH > mapAspect) {
            mapH = availH;
            mapW = availH * mapAspect;
        } else {
            mapW = availW;
            mapH = availW / mapAspect;
        }

        return {
            mapW: mapW,
            mapH: mapH,
            ox: (w - mapW) / 2,
            oy: (h - mapH) / 2
        };
    }

    function project(lon, lat) {
        return {
            x: layout.ox + (lon + 180) / 360 * layout.mapW,
            y: layout.oy + (90 - lat) / 180 * layout.mapH
        };
    }

    function rebuildCountryPath() {
        countryPath = new Path2D();
        if (!world || !world.features || !layout) {
            return;
        }

        world.features.forEach(function (feature) {
            var geom = feature.geometry;
            if (!geom || !geom.coordinates) {
                return;
            }
            var polygons = geom.type === 'Polygon' ? [geom.coordinates] : geom.coordinates;
            polygons.forEach(function (polygon) {
                polygon.forEach(function (ring) {
                    if (!ring.length) {
                        return;
                    }
                    var start = project(ring[0][0], ring[0][1]);
                    countryPath.moveTo(start.x, start.y);
                    for (var i = 1; i < ring.length; i++) {
                        var p = project(ring[i][0], ring[i][1]);
                        countryPath.lineTo(p.x, p.y);
                    }
                    countryPath.closePath();
                });
            });
        });
    }

    function sunPosition(date) {
        var rad = Math.PI / 180;
        var dayMs = 86400000;
        var J1970 = 2440588;
        var J2000 = 2451545;
        var d = date.getTime() / dayMs - 0.5 + J1970 - J2000;
        var M = rad * (357.5291 + 0.98560028 * d);
        var C = rad * (1.9148 * Math.sin(M) + 0.02 * Math.sin(2 * M) + 0.0003 * Math.sin(3 * M));
        var L = M + C + rad * 102.9372 + Math.PI;
        var dec = Math.asin(Math.sin(L) * Math.sin(rad * 23.4397));
        var ra = Math.atan2(Math.cos(rad * 23.4397) * Math.sin(L), Math.cos(L));
        var theta = rad * (280.16 + 360.9856235 * d);
        var lon = (ra - theta) / rad;
        lon = ((lon + 540) % 360) - 180;

        return { lat: dec / rad, lon: lon };
    }

    function rebuildShade(date) {
        var sun = sunPosition(date);
        var shadeCtx = shadeCanvas.getContext('2d');
        var img = shadeCtx.createImageData(SHADE_W, SHADE_H);
        var data = img.data;
        var dec = sun.lat * Math.PI / 180;
        var slon = sun.lon * Math.PI / 180;
        var sinDec = Math.sin(dec);
        var cosDec = Math.cos(dec);

        for (var y = 0; y < SHADE_H; y++) {
            var lat = (90 - y / (SHADE_H - 1) * 180) * Math.PI / 180;
            var sinLat = Math.sin(lat);
            var cosLat = Math.cos(lat);
            for (var x = 0; x < SHADE_W; x++) {
                var lon = (-180 + x / (SHADE_W - 1) * 360) * Math.PI / 180;
                var cosz = sinLat * sinDec + cosLat * cosDec * Math.cos(lon - slon);
                var i = (y * SHADE_W + x) * 4;
                var r = 0;
                var g = 0;
                var b = 0;
                var a = 0;

                if (cosz >= 0) {
                    r = 255;
                    g = 106;
                    b = 0;
                    a = 8 * Math.pow(cosz, 1.2);
                } else {
                    var depth = Math.min(1, -cosz / 0.18);
                    r = 0;
                    g = 0;
                    b = 0;
                    a = 120 + 90 * depth;
                }

                var twilight = Math.exp(-Math.pow(cosz / 0.04, 2));
                r = Math.min(255, r + 255 * twilight);
                g = Math.min(255, g + 90 * twilight);
                a = Math.min(220, a + 55 * twilight);

                data[i] = r;
                data[i + 1] = g;
                data[i + 2] = b;
                data[i + 3] = a;
            }
        }

        shadeCtx.putImageData(img, 0, 0);
        shadeAt = date.getTime();
    }

    function drawGraticule(target) {
        target.save();
        target.beginPath();
        target.strokeStyle = 'rgba(255, 106, 0, 0.14)';
        target.lineWidth = 0.6;

        var lon, lat, a, b;
        for (lon = -180; lon <= 180; lon += 15) {
            a = project(lon, 90);
            b = project(lon, -90);
            target.moveTo(a.x, a.y);
            target.lineTo(b.x, b.y);
        }
        for (lat = -75; lat <= 75; lat += 15) {
            a = project(-180, lat);
            b = project(180, lat);
            target.moveTo(a.x, a.y);
            target.lineTo(b.x, b.y);
        }
        target.stroke();

        target.beginPath();
        target.strokeStyle = 'rgba(255, 106, 0, 0.28)';
        target.lineWidth = 0.9;
        a = project(-180, 0);
        b = project(180, 0);
        target.moveTo(a.x, a.y);
        target.lineTo(b.x, b.y);
        a = project(0, 90);
        b = project(0, -90);
        target.moveTo(a.x, a.y);
        target.lineTo(b.x, b.y);
        target.stroke();
        target.restore();
    }

    function rebuildStatic() {
        if (!layout || !staticCtx) {
            return;
        }

        var now = new Date();
        if (!shadeAt || now.getTime() - shadeAt > SHADE_MS) {
            rebuildShade(now);
        }

        staticCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
        staticCtx.clearRect(0, 0, width, height);
        staticCtx.fillStyle = '#000000';
        staticCtx.fillRect(0, 0, width, height);

        drawGraticule(staticCtx);

        if (countryPath) {
            var lineW = Math.max(1.6, Math.min(2.6, layout.mapW / 560));
            staticCtx.save();
            staticCtx.lineJoin = 'round';
            staticCtx.miterLimit = 2;
            staticCtx.fillStyle = 'rgba(255, 106, 0, 0.32)';
            staticCtx.fill(countryPath, 'evenodd');
            staticCtx.strokeStyle = ORANGE;
            staticCtx.lineWidth = lineW;
            staticCtx.stroke(countryPath);
            staticCtx.restore();
        }

        staticCtx.drawImage(shadeCanvas, layout.ox, layout.oy, layout.mapW, layout.mapH);

        if (countryPath) {
            var topW = Math.max(1.2, Math.min(2.2, layout.mapW / 640));
            staticCtx.save();
            staticCtx.lineJoin = 'round';
            staticCtx.miterLimit = 2;
            staticCtx.strokeStyle = ORANGE;
            staticCtx.lineWidth = topW;
            staticCtx.stroke(countryPath);
            staticCtx.restore();
        }

        staticCtx.save();
        staticCtx.strokeStyle = 'rgba(255, 106, 0, 0.45)';
        staticCtx.lineWidth = 1;
        staticCtx.strokeRect(layout.ox + 0.5, layout.oy + 0.5, layout.mapW - 1, layout.mapH - 1);
        staticCtx.restore();
    }

    function drawPing(target, time) {
        if (!layout || !userLocation) {
            return;
        }

        var p = project(userLocation.lon, userLocation.lat);
        if (p.x < layout.ox - 20 || p.x > layout.ox + layout.mapW + 20) {
            return;
        }

        var t = time / 1000;
        var rings = 3;
        var i;

        target.save();
        target.translate(p.x, p.y);

        for (i = 0; i < rings; i++) {
            var phase = (t * 0.6 + i / rings) % 1;
            var radius = 8 + phase * 42;
            var alpha = 1 - phase;
            target.beginPath();
            target.arc(0, 0, radius, 0, Math.PI * 2);
            target.strokeStyle = 'rgba(255, 106, 0, ' + (alpha * 0.85) + ')';
            target.lineWidth = 2.2;
            target.stroke();
        }

        target.shadowColor = ORANGE;
        target.shadowBlur = 22;
        target.beginPath();
        target.arc(0, 0, 7, 0, Math.PI * 2);
        target.fillStyle = 'rgba(255, 160, 60, 0.4)';
        target.fill();

        target.beginPath();
        target.arc(0, 0, 4.2, 0, Math.PI * 2);
        target.fillStyle = ORANGE;
        target.fill();

        target.shadowBlur = 0;
        target.beginPath();
        target.arc(0, 0, 1.6, 0, Math.PI * 2);
        target.fillStyle = '#fff3e0';
        target.fill();
        target.restore();
    }

    function tick(time) {
        if (animateHeader) {
            if (shadeAt && Date.now() - shadeAt > SHADE_MS) {
                rebuildStatic();
            }

            ctx.setTransform(1, 0, 0, 1, 0, 0);
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(staticCanvas, 0, 0);
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            drawPing(ctx, time);
        }
        requestAnimationFrame(tick);
    }
})();
