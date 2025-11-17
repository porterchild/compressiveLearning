inspired by https://www.youtube.com/watch?v=1mXUFweWOug

the main idea at this point is to pressure the autoencoder bottleneck to have meaningful regularities. Simple bottlenecking only forces compression of some sort, but no pressure towards meaning in the bottleneck necessarily. 
So what if we pressured the bottleneck to be
    -regular - via being itself a compressible representation - via an autoencoder on the autoencoder, where the meta (level 2) bottleneck is regularized via 
        -L1 for sparsity
        -'meaning' as measured by similarity to the input image when casted to an image (simple image diff or other image similarity metric that's differentiable)
        -'meaning' as measured by the patch-masked reconstructibility by a foundation model like DINOv3 (casted as an image), or an LLM (casted as language)
        -etc, lots of options
    Just trying to make the latent space meaningful in itself.