		// the sun through thin wave crests: side- and back-lit waves — and the clear face of a breaker — glow green
		let vH = normalize( V.xz + vec2f( 1e-5, 0.0 ) );
		let lH = normalize( L.xz + vec2f( 1e-5, 0.0 ) );
		let back = pow( sat( dot( vH, -lH ) * 0.6 + 0.4 ), 2.5 );
		let crest = sat( crestLift ) * ( sat( ( 1.0 - N.y ) * 4.0 ) + 0.25 );
		let sss = sunLight * vec3f( 0.0072, 0.033, 0.027 ) * ( back * crest * water.sss * smoothstep( 0.0, 0.25, L.y ) * inlandOpen );
		let transmitted = sceneCol * Tview + inSun + inAmb + sss;
		// ---- together. Swamp blackwater is a darker, glassier mirror.
		let Fb = mix( F, clamp( F * 1.45 + 0.11, 0.0, 0.97 ), swampMirror * 0.72 );
		var wcol = mix( transmitted, reflCol, Fb ) + sunSpec * ( 1.0 - swampMirror * 0.35 );
#if SHEET_FRESH
		if ( swampMirror > 0.12 ) {
			wcol = mix( wcol, wcol * vec3f( 0.38, 0.48, 0.36 ), smoothstep( 0.12, 0.65, swampMirror ) * 0.82 );
			// Floating algae: mats of duckweed gathered in the still shallows, thicker along the banks; a mat's
			// fringe breaks up into clumps and single fronds, and a thin olive film lies on the water round it.
			// (The mipmaps of the baked maps do what isle23 weighed by hand: far water shows soft mats.)
			let calm = smoothstep( 0.12, 0.6, swampMirror ) * ( 1.0 - smoothstep( 1.5, 3.9, colDepth ) );
			if ( calm > 0.004 ) {
				let shoreK = 1.0 - smoothstep( 0.25, 2.4, colDepth );
				let aa = foot * 0.1;
				let th = mix( 0.64, 0.575, shoreK );
				let fringe = smoothstep( th - 0.035 - aa, th + 0.075 + aa, fxMat );
				let clump = fxFine.b;
				let cover = smoothstep( 0.98 - fringe * 1.1, 1.22 - fringe * 1.1, clump ) * calm;
				let scum = smoothstep( th - 0.12 - aa, th - 0.01 + aa, fxMat ) * ( 1.0 - cover ) * calm;
				let dwLight = sunLight * ( max( L.y, 0.0 ) * 0.7 + 0.18 ) * INV_PI + frame.skyIrradiance * 0.7;
				var matAlb = mix( vec3f( 0.016, 0.042, 0.014 ), vec3f( 0.044, 0.082, 0.022 ), sat( fxMat * 1.3 - 0.2 ) );
				matAlb *= ( 0.78 + 0.38 * clump ) * mix( 0.65, 1.0, smoothstep( 0.25, 0.85, fringe ) );
				wcol = mix( wcol, dwLight * vec3f( 0.022, 0.036, 0.014 ), scum * 0.42 );
				wcol = mix( wcol, dwLight * matAlb, cover * 0.92 );
			}
		}
#endif
		// foam: a bright diffuse scatterer under sun and sky
		let foamLit = ( sunLight * ( NdL * 0.75 + 0.25 ) * INV_PI + frame.skyIrradiance * 0.95 ) * 0.85;
		let shaded = mix( wcol, foamLit + sunSpec * 0.05, foam );
		// the water ends on the sand without a hard line: faded in over its last millimetres of depth
		let wcover = smoothstep( 0.0, mix( max( depthFw * 1.5, 0.004 ), 0.012, film ), colDepth );
#if SHEET_FRESH
		outCol = mix( sceneCol, shaded, wcover );
#else
		// ---- the trail the water leaves on the beach: sand it has just drawn back from is dark and wet (above
		// the terrain's own damp band, which is always so), mirrors the sky until the film on it has drained,
		// and keeps the foam the wave stranded at its high-water mark
		let damp = 1.0 - smoothstep( 0.25, 1.0, G.y - frame.seaLevel );
		let wetDark = swash.wet * ( 1.0 - damp ) * film;
		let sheen = swash.gloss * film;
		let strand = waterFoamCover( sat( swash.mark ), lace ) * film;
		if ( wcover < 0.003 && wetDark < 0.01 && sheen < 0.01 && strand < 0.01 ) { discard; }
		var sand = sceneCol * mix( 1.0, 0.6, wetDark );
		sand = mix( sand, reflCol, F * sheen * 0.85 ) + sunSpec * ( sheen * 0.35 );
		sand = mix( sand, foamLit, strand * 0.8 );
		outCol = mix( sand, shaded, wcover );
#endif
	} else {
		// ================================ FROM BELOW ================================
		let Nd = - Nup;
		let N = normalize( Nd + V * max( -dot( Nd, V ) + 0.03, 0.0 ) );
		let NdV = max( dot( N, V ), 1e-4 );
		// from water into air: eta = 1 / 1.333
		let F = waterFresnel( NdV, 1.0 / WATER_IOR );
		let Tt = refract( -V, N, WATER_IOR );
		let Td = normalize( select( vec3f( 0.0, 1.0, 0.0 ), Tt, dot( Tt, Tt ) > 0.5 ) );
		// the sky through Snell's window, and the sun in it (bounded: it must not bloom through the murk)
		let sunDot = sat( dot( Td, L ) );
		let through0 = hookEnvSpecular( vec3f( Td.x, max( Td.y, 0.02 ), Td.z ), 0.05 ) + sunLight * ( pow( sunDot, 900.0 ) * 24.0 + pow( sunDot, 48.0 ) * 0.45 );
		var through = min( through0, vec3f( 60.0 ) );
		// what stands above the water, seen through the window
		let dC = waterSceneDepthAt( screenUV );
		if ( dC > 0.0 && posV.z + viewDepth( dC ) > 0.0 ) {
			through = textureSampleLevel( waterSceneColor, smpLinearClamp, clamp( screenUV + N.xz * 0.02, vec2f( 0.0 ), vec2f( 1.0 ) ), 0.0 ).rgb;
		}
		// total internal reflection mirrors the lit body of the water: the very colour the murk fades to
		let deepCol = murkTint( reflect( -V, N ) );
		let foamUnder = ( frame.skyIrradiance + sunLight * 0.5 ) * 0.25;
		outCol = mix( through * ( 1.0 - F ) + deepCol * F, foamUnder, foam * 0.7 );
	}
	r.color = vec4f( min( outCol, vec3f( 16000.0 ) ), 1.0 );
	// the water mask (SceneRenderer): ( seen from below, a water surface is the visible surface )
	r.mask = vec4f( select( 0.0, 1.0, below ), 1.0, 0.0, 1.0 );
`;
// What both sheets share: ONE uniform block (the swell, the layers, the sea state — written each frame by
// WaterSheets.update) and ONE module (the code above and its textures).
//   terrainGPU     the terrain's GPU side: its height texture carries the ground and the fresh waters' weights,
//                  its shore texture the travel-time field the surf runs on
//   sceneRenderer  its opaque colour / depth copy is what is seen through the water; its hull mask keeps the
//                  sea out of the boat
//   clouds         optional: their shadow on the water
//   quality        'light' | 'balanced' | 'high'
export function createWaterShared( { terrainGPU, sceneRenderer, clouds = null, quality = 'balanced' } ) {
	const tier = WATER_TIERS[ quality ] || WATER_TIERS.balanced;
	const tex = getWaterTextures();
	const v4 = () => new Vector4( 0, 0, 0, 0 );
	const params = new UniformBlock( 'WaterParams', {
		swell0: [ 'vec4f', v4() ], swell1: [ 'vec4f', v4() ], swell2: [ 'vec4f', v4() ],
		layer0: [ 'vec4f', v4() ], layer1: [ 'vec4f', v4() ], layer2: [ 'vec4f', v4() ],
		layerOff01: [ 'vec4f', v4() ], layerOff2: [ 'vec4f', v4() ],
		fresh0: [ 'vec4f', v4() ], fresh1: [ 'vec4f', v4() ], freshOff: [ 'vec4f', v4() ],
		// the open sea's Gerstner trains ( kx, kz, phase, amplitude ) / ( length, shoaling depth, chop a / k, a k )
		waveA: [ `vec4f[${ SEA_N }]`, new Float32Array( SEA_N * 4 ) ],
		waveB: [ `vec4f[${ SEA_N }]`, new Float32Array( SEA_N * 4 ) ],
		sea: [ 'vec4f', new Vector4( 3.5, 0, 0.29, 0.5 ) ], // ( Hs m, storm 0..1, 1 / Hs, whitecap threshold on the Jacobian )
		mesh: [ 'vec4f', new Vector4( 0.03, 0.22, 1600, BEACH_LIFT ) ], // the sea fan's vertex spacing per metre of distance: near, far; where near ends; the beach stand-in's lift
		// the surf (WaveWGSL.js): ( period, amplitude, variation, gamma ) ( break span, curl, run-up, enabled )
		// ( clock, origin x, origin z, highest swash ) ( 0, drying time, the swell's crest axis x, z )
		shoreA: [ 'vec4f', new Vector4( 9, 0.34, 0.55, 0.78 ) ],
		shoreB: [ 'vec4f', new Vector4( 0.13, 1, 1, 1 ) ],
		shoreC: [ 'vec4f', new Vector4( 0, 0, 0, 1.9 ) ],
		shoreD: [ 'vec4f', new Vector4( 0, 28, 1, 0 ) ],
		foamDrift: [ 'vec2f', new Vector2() ],
		caps: [ 'f32', 0.25 ], // whitecaps: 0 none .. 1 a gale's
		surf: [ 'f32', 0.55 ], // surf at the beach
		surfPhase: [ 'f32', 0 ],
		roughness: [ 'f32', 0.035 ],
		sss: [ 'f32', 1 ],
		backscatter: [ 'f32', 0.035 ],
		hullActive: [ 'f32', 0 ],
	}, { label: 'water' } );
	// the renderer's own { value } handle drives the hull switch (set just before the water pass)
	if ( sceneRenderer.hullMaskActive ) params.fields.hullActive = sceneRenderer.hullMaskActive;
	const cloudsOn = !! ( tier.cloudShadow && clouds && clouds.module );
	const module = new ShaderModule( {
		name: 'waterSheet',
		deps: [ commonModule, shadowModule, terrainGPU.module, waterFxModule(), ...( cloudsOn ? [ clouds.module ] : [] ) ],
		uniforms: params,
		uniformName: 'water',
		bindings: {
			waterWaveTex: { texture: tex.wave },
			waterSceneColor: { texture: sceneRenderer.opaqueCopy.texture },
			waterSceneDepth: { texture: sceneRenderer.opaqueCopy.depthTexture, sampleType: 'unfilterable-float' },
			waterHullMask: { texture: sceneRenderer.hullMaskRT.texture, sampleType: 'unfilterable-float' },
		},
		code: WATER_WGSL + WAVES_WGSL,
	} );
	return { params, module, tier, cloudsOn, textures: tex };
}
// shared: createWaterShared()'s. fresh: false for the sea sheet, true for the lakes', rivers' and marshes'.
export function createSheetMaterial( { shared, fresh = false } ) {
	const { tier } = shared;
	return new Material( {
		name: fresh ? 'freshSheet' : 'seaSheet',
		modules: [ shared.module ],
		lit: false, // shaded here, whole
		side: 'double', // the back side is the surface seen from under water
		transparent: false, // it draws what is behind it itself, from the frame's opaque copy: no blending
		depthWrite: true,
		varyings: { vWave: 'f32', vSurf: 'f32', vDepth: 'f32', vRest: 'vec2f' },
		defines: {
			IS_WATER: 1,
			NO_GROUND_BOUNCE: 1,
			SHEET_FRESH: fresh ? 1 : 0,
			WATER_LAYERS: tier.layers,
			WATER_LAND_REFLECT: tier.landReflect,
			WATER_CLOUD_SHADOW: shared.cloudsOn ? 1 : 0,
			WATER_SUN_SHADOW: tier.sunShadow,
		},
		vertex: VERTEX,
		output: OUTPUT.replace( /\bWATER_SMP\b/g, tier.sampler ),
	} );
}
