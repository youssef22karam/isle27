		S.amplitude = this.surfAmp || 0; S.variation = SH.variation.value; S.gamma = clamp( SH.gamma.value, 0.3, 1.5 ); S.breakSpan = SH.breakSpan.value;
		const A0 = shoreWaveAmp( m, along, S ), An = shoreWaveAmp( m + Math.sign( u ), along, S );
		const A = A0 + ( An - A0 ) * sstep( 0.32, 0.5, Math.abs( u ) ) * 0.5;
		// the depth under the wave's crest sets its breaking state
		const level = G.seaLevel.value || 0;
		const dc = level - data.heightAt( x + dx * u * lam, z + dz * u * lam );
		const dB = dc + ( depth - dc ) * sstep( 0.3, 0.5, Math.abs( u ) );
		const B = shoreBreak( A, dB, S, this._brk ), curl = SH.curl.value, p0 = this._p0, p1 = this._p1;
		const at = ( uu ) => { shoreProfile( uu, lam, B, curl, p0 ); return shoreProfile( uu + p0.x * env / lam, lam, B, curl, p1 ).y * env; };
		const e = 0.5, h0 = at( u );
		out.h = h0;
		out.g = clamp( ( at( u - e / lam ) - h0 ) / e, - 1.5, 1.5 );
		out.dx = dx;
		out.dz = dz;
		return out;
	}
	// The water's surface at a local place: its height, its unit normal's x and z, the still level and the depth
	// of water there. Term for term what the vertex shader draws (SheetMaterial.js / WaveWGSL.js): the open sea's
	// trains and the shore wave on the sea, fresh water's small swell on lakes, rivers and marshes, and the
	// hand-over between the two where a river runs into the sea.
	surfaceAt( x, z, out = {} ) {
		const data = this.data, w = sampleWeights( data, x, z, this._w );
		const level = w.w > 0.5 ? levelAt( data, x, z ) : ( G.seaLevel.value || 0 );
		const depth = level - data.heightAt( x, z );
		const fresh = sstep( 0, 0.5, w.w );
		let h = 0, gx = 0, gz = 0;
		if ( fresh > 0 ) {
			const D = STILL.disp, sum = Math.max( w.lake + w.river + w.swamp, 1e-3 );
			const still = 1 + ( ( w.lake * D.lake + w.river * D.river + w.swamp * D.swamp ) / sum - 1 ) * w.w;
			const amp = ( SHOAL_MIN + ( 1 - SHOAL_MIN ) * sstep( SHOAL_FROM, SHOAL_DEEP, depth ) ) * still * fresh;
			for ( const s of this.swell ) {
				const ph = x * s.kx + z * s.kz + s.phase, c = s.amp * Math.cos( ph ) * amp;
				h += s.amp * Math.sin( ph ) * amp;
				gx += c * s.kx;
				gz += c * s.kz;
			}
		}
		if ( fresh < 1 ) {
			const seaK = 1 - fresh, sea = this._seaAt( x, z, depth, this._sea ), shore = this._shoreAt( x, z, depth, this._shr );
			// no trough goes through the bed (the shaders' seaTroughFloor) ...
			let hs = Math.max( sea.h + shore.h, - Math.max( depth, 0 ) * ( 4 + ( 0.8 - 4 ) * sstep( 0.6, 1.6, depth ) ) );
			// ... and where the backwash draws the sea off the lower beach face, the swash film is the surface
			if ( depth > 0 ) {
				const front = 0.35 + depth / SHORE.beachSlope;
				hs = Math.max( hs, - depth + Math.min( front * 0.08, Math.max( front - 0.1, 0 ) * SHORE.beachSlope * 0.22 + 0.03 ) );
			}
			h += hs * seaK;
			gx += ( sea.gx + shore.g * shore.dx ) * seaK;
			gz += ( sea.gz + shore.g * shore.dz ) * seaK;
		}
		const inv = 1 / Math.hypot( gx, 1, gz );
		out.height = level + h;
		out.nx = - gx * inv;
		out.nz = - gz * inv;
		out.level = level;
		out.depth = depth;
		return out;
	}
	// Each frame, after the camera has moved: the waves run on, the sea sheet follows the eye, and the water over
	// the eye is worked out. Returns { wet, under, surface, level, depth, lake, river, swamp, w } and writes the
	// frame's murk fields.
	update( dt, camera ) {
		const data = this.data, cam = camera.position, eye = this.eye;
		this._refVX = cam.x + ( data.offsetX || 0 );
		this._refVZ = cam.z + ( data.offsetZ || 0 );
		this._trackShore( cam.x, cam.z );
		this._advance( dt );
		const seaLevel = G.seaLevel.value || 0;
		this.sea.position.set( cam.x, seaLevel, cam.z );
		// the beach stand-in stays under the eye: it is lifted less when the eye is close to the sand
		this.params.fields.mesh.value.w = clamp( 0.6 * ( cam.y - data.heightAt( cam.x, cam.z ) ), 0.06, BEACH_LIFT );
		// ---- whose water is over the eye, where is its surface, and is the eye under it?
		sampleWeights( data, cam.x, cam.z, eye );
		const s = this.surfaceAt( cam.x, cam.z, this._s );
		eye.level = s.level;
		eye.surface = s.height;
		eye.wet = s.depth > 0;
		// a few centimetres of give, so an eye right at the surface does not flicker between the two states
		eye.under = eye.wet && cam.y < eye.surface + ( eye.under ? 0.04 : - 0.04 );
		eye.depth = eye.under ? Math.max( 0, eye.surface - cam.y ) : 0;
		// ---- the murk of that water, by the same weights; its distances from the kelp radius
		const F = FrameUniforms.fields;
		const night = G.night.value || 0;
		const day = Math.max( 0.14, 1 - night * 0.84 ); // the kelp world's own day factor
		const k = eye.w / Math.max( eye.lake + eye.river + eye.swamp, 1e-3 );
		const of = ( T, i ) => T.sea[ i ] * ( 1 - eye.w ) + ( eye.lake * T.lake[ i ] + eye.river * T.river[ i ] + eye.swamp * T.swamp[ i ] ) * k;
		// daylight dies with depth: the water darkens as the eye goes down
		const dim = day * ( 0.34 + 0.66 * Math.exp( - eye.depth * 0.05 ) );
		F.murkColor.value.setRGB( of( MURK, 0 ) * dim, of( MURK, 1 ) * dim, of( MURK, 2 ) * dim );
		F.murkAbs.value.set( of( MURK_ABS, 0 ), of( MURK_ABS, 1 ), of( MURK_ABS, 2 ) );
		const sunUp = sstep( 0.02, 0.3, G.sunDir.value.y ) * ( 1 - night );
		F.murkGlow.value = ( MURK_GLOW.sea * ( 1 - eye.w ) + ( eye.lake * MURK_GLOW.lake + eye.river * MURK_GLOW.river + eye.swamp * MURK_GLOW.swamp ) * k ) * sunUp;
		F.murkStart.value = this.murkStart;
		F.murkEnd.value = this.murkEnd;
		F.murkLevel.value = eye.surface;
		return eye;
	}
	// what is drawn: for the summary and the console (window.__islands.water.stats())
	stats() {
		const tris = ( m ) => ( m.visible && m.geometry.index ? m.geometry.index.count / 3 : 0 );
		return {
			drawCalls: 1 + ( this.fresh.visible ? 1 : 0 ), seaTriangles: tris( this.sea ), freshBodies: this.bodies.length, freshTriangles: tris( this.fresh ),
			bakeMs: this.shared.textures.ms, baked: this.shared.textures.stats, swellAmp: this.swellAmp, tier: this.shared.tier,
			seaHs: this.seaHs, seaChop: this.seaChop, surfAmp: this.surfAmp, breaker: breakerHeight( this.surfAmp || 0, this.shoreState.gamma.value ), surfPeriod: this._shoreP,
		};
	}
}
